//! Python bindings, built with the `python` feature.
//!
//! The doc comments on the classes below are numpy-style Python docstrings: pyo3 exposes them as
//! `__doc__`.

use std::sync::Arc;
use std::ops::Deref;
use std::collections::HashSet;

use pyo3::prelude::*;
use pyo3::exceptions::{PyValueError,PyIOError,PyKeyError,PyIndexError,PyTypeError,PyRuntimeError};
use pyo3::buffer::PyBuffer;
use pyo3::types::{PyByteArray, PyBytes};
use rand::prelude::*;
use rand_xorshift::XorShiftRng;

use crate::graph::{Graph as CGraph,NodeID};
use crate::vocab::Vocab;
use crate::distance::{Distance as EDist};
use crate::geometry::{Curvature, Geometry};
use crate::embeddings::{EmbeddingStore,DimensionMismatch,Query as CoreQuery};
use crate::feature_store::FeatureSet as CoreFeatureSet;
use crate::named_graph::NamedGraph;
use crate::feature_store::FeatureNamespace as CoreFeatureNamespace;
use crate::embeddings::NodeEmbeddingsBuilder as CoreNodeEmbeddingsBuilder;
use crate::algos::aggregator::{FeatureAggregator as CoreFeatureAggregator, NodeEmbedder as CoreNodeEmbedder};
use crate::algos::emb_aligner::{AlignMethod, EmbeddingAligner as CoreEmbeddingAligner, ALIGN_SEED};
use crate::embeddings::NodeEmbeddings as CoreNodeEmbeddings;
use crate::io::{EmbeddingLoadError,FeatureFileError,GraphLoadError};

use crate::algos::alignment::{NeighborhoodAligner as NA, AnyNeighbors, EdgeNeighbors, PprNeighbors};
use crate::algos::ann::{Ann, ANN_SEED};
use crate::algos::connected::connected_components;
use crate::algos::dist::DistanceEmbedder as CoreDistanceEmbedder;
use crate::algos::ep::attention::AttentionWeights;
use crate::algos::ep::{EmbeddingPropagation,LossWeighting as EPLW};
use crate::algos::ep::loss::Loss;
use crate::algos::ep::model::FeatureModel;
use crate::algos::ep::negatives::{HardNegatives, NearestNegatives, NegativeTypes};
use crate::algos::feat_propagation::{DEFAULT_THRESHOLD as PROPAGATION_THRESHOLD, DEFAULT_MAX_ITERS as PROPAGATION_MAX_ITERS};
use crate::algos::graph_ann::{GraphAnn as CoreGraphAnn, GRAPH_ANN_SEED};
use crate::algos::grwr::{Steps as GSteps,GuidedRWR};
use crate::algos::instantembedding::{InstantEmbeddings as IE,Estimator};
use crate::algos::lpa::ClusterLpa;
use crate::algos::lsr::{LSR as ALSR, TournamentBuilder as CoreTournamentBuilder, Tournament as CoreTournament};
use crate::algos::pprembed::PPREmbed;
use crate::algos::pprrank::{PprRank, Loss as PprLoss};
use crate::algos::grad_utils::optimizer::{OptimizerKind, WeightDecay};
use crate::algos::policy_evaluation::{PolicyEvaluation as PEA, NodeRewards};
use crate::algos::rwr::{RWR,SparsePpr,ROLLOUT_SEED,seeded_rollouts};
use crate::algos::slpa::Slpa;
use crate::algos::smci::{SupervisedMCIteration, PairRewards};
use crate::algos::utils::Sample;
use crate::error::Error;
use crate::named_graph::{GraphBuilder as CoreGraphBuilder, GraphLoadOptions};
use crate::algos::fastrp::FastRP;
use crate::algos::vpcg::{VPCG, FeatureWeight as VFeatureWeight, VpcgFeatureMappings as CoreVpcgFeatureMappings};


impl From<Error> for PyErr {
    fn from(e: Error) -> PyErr {
        match e {
            Error::Io(_) => PyIOError::new_err(e.to_string()),
            Error::UnknownNode { .. } => PyKeyError::new_err(e.to_string()),
            Error::NodeIdOutOfRange { .. } => PyIndexError::new_err(e.to_string()),
            Error::GraphLoad(e) => e.into(),
            Error::EmbeddingLoad(e) => e.into(),
            Error::FeatureFile(e) => e.into(),
            Error::VocabMismatch(_) | Error::DimensionMismatch(_) | Error::Malformed { .. }
                | Error::InvalidArgument(_) => PyValueError::new_err(e.to_string()),
            Error::WouldCopyGraph => PyRuntimeError::new_err(e.to_string())
        }
    }
}

impl From<GraphLoadError> for PyErr {
    fn from(e: GraphLoadError) -> PyErr {
        match e {
            GraphLoadError::Io(_) => PyIOError::new_err(e.to_string()),
            _ => PyValueError::new_err(e.to_string())
        }
    }
}

impl From<EmbeddingLoadError> for PyErr {
    fn from(e: EmbeddingLoadError) -> PyErr {
        match e {
            EmbeddingLoadError::Io(_) => PyIOError::new_err(e.to_string()),
            EmbeddingLoadError::DuplicateNode(_) => PyKeyError::new_err(e.to_string()),
            EmbeddingLoadError::Parse(_) | EmbeddingLoadError::DimensionMismatch =>
                PyValueError::new_err(e.to_string())
        }
    }
}

impl From<FeatureFileError> for PyErr {
    fn from(e: FeatureFileError) -> PyErr {
        match e {
            FeatureFileError::Io(_) => PyIOError::new_err(e.to_string()),
            FeatureFileError::Malformed(_) | FeatureFileError::SharedNamespaceClash(_) =>
                PyValueError::new_err(e.to_string())
        }
    }
}

/// Validates a warm start, then takes its store out of the Python object, which is left with
/// zero-dimensional embeddings: the training loop needs the store by value, and copying it could
/// double the memory used.
fn take_warm_start(
    graph: &NamedGraph,
    features: &mut CoreFeatureSet,
    feature_embeddings: Option<&mut NodeEmbeddings>
) -> PyResult<Option<CoreNodeEmbeddings>> {
    features.prepare_for_learning(graph, feature_embeddings.as_deref().map(|f| &f.inner))?;
    Ok(feature_embeddings.map(|fes| {
        let empty = EmbeddingStore::new(fes.vocab.len(), 0, EDist::Cosine);
        let store = std::mem::replace(&mut fes.embeddings, empty);
        CoreNodeEmbeddings { vocab: fes.vocab.clone(), embeddings: store }
    }))
}

/// Defines a constant seed for use when a seed is not provided.  This is specifically hardcoded to
/// allow for deterministic performance across all algorithms using any stochasticity.
const SEED: u64 = crate::DEFAULT_SEED;

/// Simplifies a lot of the type signatures
type FQNode = (String, String);

fn convert_node_id_to_fqn(
    vocab: &Vocab,
    node_id: NodeID
) -> FQNode {
    vocab.get_name_owned(node_id).expect("node ids come from this vocab")
}


fn dimension_error(e: DimensionMismatch) -> PyErr {
    Error::from(e).into()
}

/// Resolves a Python-style index, where negative values count back from the end.
fn resolve_index(mut idx: isize, len: usize) -> Option<usize> {
    let len = len as isize;
    if idx < 0 {
        idx += len;
    }
    if idx < 0 || idx >= len {
        None
    } else {
        Some(idx as usize)
    }
}

/// Convenience method for getting an internal node id from pretty name
fn get_node_id<A: AsRef<str>, B: AsRef<str>>(
    vocab: &Vocab, 
    node_type: A,
    node_name: B 
) -> PyResult<NodeID> {
    Ok(vocab.node_id(node_type.as_ref(), node_name.as_ref())?)
}


/// Type of Query to issue: a direct node lookup or an embedding
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct Query {
    query: CoreQuery
}

#[pymethods]
impl Query {

    ///    Creates a query using a node type and name as lookup.
    ///
    ///    Parameters
    ///    ----------
    ///    node_type : str 
    ///        The type of node.
    ///    node_name : str
    ///        The name of the node
    ///
    ///    Returns
    ///    -------
    ///    Query
    #[staticmethod]
    pub fn node(
        node_type: String,
        node_name: String
    ) -> Self {
        Query { query: CoreQuery::Node(node_type, node_name) }
    }

    ///    Creates a query using a provided embedding.
    ///
    ///    Parameters
    ///    ----------
    ///    emb :  List[float]
    ///        A list of floating point numbers to lookup.
    ///
    ///    Returns
    ///    -------
    ///    Query

    #[staticmethod]
    pub fn embedding(
        emb: Vec<f32>
    ) -> Self {
        Query { query: CoreQuery::Embedding(emb) }
    }

    ///    Creates a Query using a referenced NodeID
    ///
    ///    Parameters
    ///    ----------
    ///    node_id :  Integer
    ///        NodeID
    ///
    ///    Returns
    ///    -------
    ///    Query
    #[staticmethod]
    pub fn node_id(
        node_id: NodeID
    ) -> Self {
        Query { query: CoreQuery::NodeId(node_id) }
    }
 
}


///    Contains the set of distance metrics used by NodeEmbeddings, typically application
///    dependent.
///
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone,PartialEq)]
pub enum Distance {
    /// Uses Cosine distance - useful for general embedding problems.
    Cosine,
    
    /// Euclidean distance
    Euclidean,

    /// Simple un-normalized dot products.
    Dot,

    /// Landmark triangulation distance, useful for Distance embeddingsji
    ALT,

    /// Computes the jaccard between embeddings, treating each value as a discrete class
    Jaccard,

    /// Computes the hamming distance between embeddings, treating each value as a discrete class
    Hamming
}

impl Distance {
    fn to_edist(&self) -> EDist {
        match self {
            Distance::Cosine => EDist::Cosine,
            Distance::Dot => EDist::Dot,
            Distance::Euclidean => EDist::Euclidean,
            Distance::ALT => EDist::ALT,
            Distance::Hamming => EDist::Hamming,
            Distance::Jaccard => EDist::Jaccard
        }
    }

    fn from_edist(dist: EDist) -> AnyDistance {
        AnyDistance::Simple(match dist {
            EDist::Cosine => Distance::Cosine,
            EDist::Dot => Distance::Dot,
            EDist::Euclidean => Distance::Euclidean,
            EDist::ALT => Distance::ALT,
            EDist::Hamming => Distance::Hamming,
            EDist::Jaccard => Distance::Jaccard,
            EDist::Poincare(curvature) => return AnyDistance::Poincare(PoincareDistance { curvature })
        })
    }

}

///    Hyperbolic distance in the Poincaré ball of curvature -c, for embeddings trained with
///    geometry="poincare" (EmbeddingPropagator, or the GPU trainer's --geometry poincare).  Use
///    it wherever a Distance is accepted, for example NodeEmbeddings.load(path,
///    PoincareDistance(0.3)).
///
///    Parameters
///    ----------
///    curvature : Float
///        The ball's curvature magnitude c, as trained.  Must be positive.
///
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct PoincareDistance {
    curvature: Curvature
}

#[pymethods]
impl PoincareDistance {
    #[new]
    pub fn new(curvature: f32) -> PyResult<Self> {
        Ok(PoincareDistance { curvature: Curvature::new(curvature)? })
    }

    #[getter]
    pub fn curvature(&self) -> f32 {
        self.curvature.value()
    }

    pub fn compute(&self, e1: Vec<f32>, e2: Vec<f32>) -> f32 {
        self.curvature.distance(e1.as_slice(), e2.as_slice())
    }

    pub fn __eq__(&self, other: &Self) -> bool {
        self.curvature == other.curvature
    }

    pub fn __repr__(&self) -> String {
        format!("PoincareDistance(curvature={})", self.curvature.value())
    }
}

/// Any distance a NodeEmbeddings can use: one of the Distance values, or a PoincareDistance.
#[derive(FromPyObject, IntoPyObject)]
pub enum AnyDistance {
    Simple(Distance),
    Poincare(PoincareDistance)
}

impl AnyDistance {
    fn to_edist(&self) -> EDist {
        match self {
            AnyDistance::Simple(d) => d.to_edist(),
            AnyDistance::Poincare(p) => EDist::Poincare(p.curvature)
        }
    }
}

#[pymethods]
impl Distance {
    pub fn compute(
        &self,
        e1: Vec<f32>,
        e2: Vec<f32>
    ) -> f32 {
        self.to_edist().compute(e1.as_slice(), e2.as_slice())
    }
}

/// 
/// Core Graph library in Cloverleaf.
///
/// Graphs contain a list of nodes, defined by their type and their name, and a list of directional edges
/// and corresponding weights that describe node connections.  
///
/// Graphs are encoded using Compressed Sparse Row Format to minimize
/// memory costs and allow for large graphs to be constructed on commodity systems.  Further, edge
/// weights are encoded using CDF format to optimizes certain access patterns, such as weighted
/// random walks.The downside is this makes graphs immutable: there are no update or delete methods available 
/// for defined graphs.
#[pyclass]
pub struct Graph {
    inner: NamedGraph
}

/// Little-endian int64s in a writable bytearray, so numpy wraps them without a copy.
fn i64_bytes<'py>(py: Python<'py>, values: &[usize]) -> Bound<'py, PyByteArray> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| (*v as i64).to_le_bytes()).collect();
    PyByteArray::new(py, &bytes)
}

/// Little-endian float32s in a writable bytearray.
fn f32_bytes<'py>(py: Python<'py>, values: &[f32]) -> Bound<'py, PyByteArray> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    PyByteArray::new(py, &bytes)
}

impl From<NamedGraph> for Graph {
    fn from(inner: NamedGraph) -> Self {
        Graph { inner }
    }
}

impl Deref for Graph {
    type Target = NamedGraph;
    fn deref(&self) -> &NamedGraph {
        &self.inner
    }
}

impl std::ops::DerefMut for Graph {
    fn deref_mut(&mut self) -> &mut NamedGraph {
        &mut self.inner
    }
}

#[pymethods]
impl Graph {

    ///    Checks if a node is defined within the graph.
    ///
    ///    Parameters
    ///    ----------
    ///    name :  FQNode
    ///        A tuple containing the (node_type, node_name) to lookup.
    ///
    ///    Returns
    ///    -------
    ///    bool
    ///     Returns True if the node is defined in the graph, False otherwise
    pub fn contains_node(&self, name: FQNode) -> bool {
        self.inner.contains_node(&name.0, &name.1)
    }

    ///    Returns the number of nodes that are defined in the graph
    ///
    ///    Parameters
    ///    ----------
    ///
    ///    Returns
    ///    -------
    ///    Int
    pub fn nodes(&self) -> usize {
        self.graph.len()
    }

    ///    Returns the number of edges defined in the graph.
    ///
    ///    Parameters
    ///    ----------
    ///
    ///    Returns
    ///    -------
    ///    Int
    ///     
    pub fn edges(&self) -> usize {
        self.graph.edges()
    }

    ///    Returns the set of outbound nodes and corresponding edge weights for a given node in the Graph.
    ///
    ///    Parameters
    ///    ----------
    ///    node: FQNode
    ///        A tuple containing the (node_type, node_name) to lookup.
    ///
    ///    normalized: Bool - optional:  
    ///        If provided, returns transition probability.  If omitted, returns in CDF format
    ///        which allows for fast weighted random sampling.
    ///
    ///    Returns
    ///    -------
    ///    (List[(str, str)], List[float])
    ///     Set of edges and the corresponding set of weights.
    ///
    ///     Throws a KeyError if the node doesn't exist in the graph
    ///     
    #[pyo3(signature = (node, normalized=None))]
    pub fn get_edges(&self, node: FQNode, normalized: Option<bool>) -> PyResult<(Vec<FQNode>, Vec<f32>)> {
        let (edges, weights) = self.inner.get_edges(&node.0, &node.1, normalized.unwrap_or(false))?;
        let names = edges.iter().map(|id| convert_node_id_to_fqn(&self.vocab, *id)).collect();
        Ok((names, weights))
    }

    ///    Returns an interator to the nodes defined in the graph
    ///
    ///    Parameters
    ///    ----------
    ///
    ///    Returns
    ///    -------
    ///    Iterator[(str, str)]
    ///         An iterator emitting node types and node names defined in the graph.
    ///     
    pub fn vocab(&self) -> VocabIterator {
        VocabIterator::new(self.vocab.clone())
    }

    ///    The graph as flat arrays, for numpy (`np.frombuffer(offsets, np.int64)` etc.).
    ///    
    ///    Returns
    ///    -------
    ///    (bytearray, bytearray, bytearray)
    ///        Row offsets (nodes + 1 int64s; node v's edges are offsets[v]:offsets[v + 1]), each
    ///        edge's target node id (int64), and each edge's transition probability (float32;
    ///        each node's sum to 1).  Undirected graphs hold every edge in both directions.
    ///    
    pub fn csr<'py>(&self, py: Python<'py>) -> (Bound<'py, PyByteArray>, Bound<'py, PyByteArray>, Bound<'py, PyByteArray>) {
        let (offsets, columns, probabilities) = py.detach(|| self.inner.graph().csr_arrays());
        (i64_bytes(py, &offsets), i64_bytes(py, &columns), f32_bytes(py, &probabilities))
    }

    ///    Every node's name, in node id order (`vocab()` gives types and names together).
    pub fn node_names(&self) -> Vec<String> {
        self.vocab.names().into_iter().map(|n| n.to_string()).collect()
    }

    ///    Every node's type, compactly.
    ///    
    ///    Returns
    ///    -------
    ///    (List[str], bytearray)
    ///        The node types, and each node's type as an index into them (int64), in node id
    ///        order.
    ///    
    pub fn node_type_ids<'py>(&self, py: Python<'py>) -> (Vec<String>, Bound<'py, PyByteArray>) {
        let types = self.vocab.node_types().into_iter().map(|t| t.to_string()).collect();
        let ids: Vec<usize> = self.vocab.node_type_ids().into_iter().map(|t| t as usize).collect();
        (types, i64_bytes(py, &ids))
    }

    ///    Saves a graph to disk at the provided path.
    ///
    ///    Parameters
    ///    ----------
    ///    path : String
    ///     Where to save the the graph.
    ///
    ///    Returns
    ///    -------
    ///     
    #[pyo3(signature = (path, comp_level=None))]
    pub fn save(&self, path: &str, comp_level: Option<u32>) -> PyResult<()> {
        Ok(self.inner.save(path, comp_level)?)
    }
    
    /**
     * Transposes a graph, swapping directions of the edges and associated weights, returning a new
     * graph.
     *
     *   Returns
     *    -------
     *    Graph
     *      A new graph constructed from the transpose of an existing graph
     **/
    pub fn transpose(&self) -> Graph {
        Graph::from(self.inner.transpose())
    }

    /// Returns the number of nodes in the graph
    pub fn __len__(&self) -> PyResult<usize> {
        Ok(self.nodes())
    }
    
    /// Simple represetnation of the Graph
    pub fn __repr__(&self) -> String {
        format!("Graph<Nodes={}, Edges={}>", self.graph.len(), self.graph.edges())
    }

    #[staticmethod]
    ///    Loads a graph from disk
    ///
    ///    Parameters
    ///    ----------
    ///    path : str
    ///        Path to load graph from, in graph format.
    ///    
    ///    edge_type : EdgeType
    ///        EdgeType to use, either Directed or Undirected
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    #[pyo3(signature = (path, edge_type, chunk_size=None, skip_rows=None, weighted=None, deduplicate=None))]
    pub fn load(
        py: Python<'_>,
        path: &str, 
        edge_type: EdgeType, 
        chunk_size: Option<usize>,
        skip_rows: Option<usize>,
        weighted: Option<bool>,
        deduplicate: Option<bool>
    ) -> PyResult<Self> {
        let d = GraphLoadOptions::default();
        let options = GraphLoadOptions {
            chunk_size: chunk_size.unwrap_or(d.chunk_size),
            skip_rows: skip_rows.unwrap_or(d.skip_rows),
            weighted: weighted.unwrap_or(d.weighted),
            deduplicate: deduplicate.unwrap_or(d.deduplicate)
        };
        py.detach(move || Ok(Graph::from(NamedGraph::load(path, edge_type.into(), &options)?)))
    }

}

/// Basic RP3b walker
#[pyclass]
#[derive(Clone)]
struct RandomWalker {
    rwr: RWR,
    /// As given, for the repr.
    beta: Option<f32>
}

#[pymethods]
impl RandomWalker {

    ///    Instantiates a random walker instance which can perform random walks on a graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    restarts : Float
    ///        If restarts is ~ (0,1), performs probabalistic termination (ie. pagewalk).  If
    ///        restarts is [1,inf], performs fixed length walks (ie. rp3b, pixie).
    ///    
    ///    walks : Int
    ///        Number of random walks to perform.  The higher the number, the higher the fidelity
    ///        of local neighborhood at the expense of more compute.  100_000 is usually a good
    ///        number to start with.
    ///    
    ///    beta : Float - Optional
    ///        If provided, beta ~ [0,1] specifes how much to discount node impact as a function of its degree.
    ///        Higher betas discount popular nodes more, biasing toward rarer nodes.  Lower betas
    ///        reinforce popular nodes more.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    #[new]
    #[pyo3(signature = (restarts, walks, beta=None))]
    fn new(restarts: f32, walks: usize, beta: Option<f32>) -> PyResult<Self> {
        let mut rwr = RWR::from_restarts(restarts, walks)?;
        rwr.beta = beta.unwrap_or(rwr.beta);
        Ok(RandomWalker { rwr, beta })
    }

    /// Simple representation of the RandomWalker
    pub fn __repr__(&self) -> String {
        format!("RandomWalker<restarts={:?}, walks={}, beta={:?}>", self.rwr.steps, self.rwr.walks, self.beta)
    }

    ///    Performs a random walk on a graph, returning a list of nodes and their approxmiate
    ///    scores where higher scores indicate a higher likelihood to terminate on those nodes.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to perform random walks on
    ///    
    ///    node : FQNode
    ///        Fully qualified node: (NodeType, NodeName)
    ///    
    ///    seed : Int - Optional
    ///        If provided, sets the random seed.  Otherwise, uses a global fixed seed.
    ///    
    ///    k : Int - Optional
    ///        If provided, truncates the list to the top K.
    ///    
    ///    filter_type : String or List[String] - Optional
    ///        If provided, only returns nodes that match the provided node type.
    ///    
    ///    weighted : Bool - Optional
    ///        Whether to perform a weighted random walk.  Default is True.
    ///    
    ///    Returns
    ///    -------
    ///    List[(FQNode, Float)] - Can throw exception
    ///        List of fully qualified nodes and their fractional scores.
    ///
    #[pyo3(signature = (graph, node, seed=None, k=None, filter_type=None, single_threaded=None, weighted=None))]
    pub fn walk(
        &self, 
        graph: &Graph,
        node: FQNode, 
        seed: Option<u64>, 
        k: Option<usize>, 
        filter_type: Option<&Bound<'_, PyAny>>,
        single_threaded: Option<bool>,
        weighted: Option<bool>
    ) -> PyResult<Vec<(FQNode, f32)>> {
        let node_id = graph.node_id(&node.0, &node.1)?;
        let rwr = RWR {
            single_threaded: single_threaded.unwrap_or(self.rwr.single_threaded),
            seed: seed.unwrap_or(self.rwr.seed),
            ..self.rwr
        };
        let results = rwr.walk_scores(graph.graph(), node_id, weighted.unwrap_or(true));

        let fts = convert_filter_type(filter_type)?;
        Ok(graph.vocab.top_k_named(results, k, fts.as_ref()))
    }

}

/// Rp3b walker with the ability to bias walks according to a provided embedding set.
#[pyclass]
#[derive(Clone)]
struct BiasedRandomWalker {
    restarts: f32,
    walks: usize,
    beta: Option<f32>,
    blend: Option<f32>,
}

#[pymethods]
impl BiasedRandomWalker {

    #[new]
    ///    Creates a BiasedRandomWalker instance.
    ///
    ///    BiasedRandomWalkers perform random walks while allowing external embeddings to influence
    ///    the direction a random walker takes.  When two nodes have a closer distance, the
    ///    randomwalker will reweight scores to explore in that direction more often.  This is
    ///    helpful when wanting to perform a random walk but also have it focus on areas compatible
    ///    with embeddings - for example, random walks between queries and products, where the
    ///    embeddings represent user preferences.
    ///    
    ///    Parameters
    ///    ----------
    ///    restarts : Float
    ///        If restarts is ~ (0,1), performs probabalistic termination (ie. pagewalk).  If
    ///        restarts is [1,inf], performs fixed length walks (ie. rp3b, pixie).
    ///    
    ///    walks : Int
    ///        Number of random walks to perform.  The higher the number, the higher the fidelity
    ///        of local neighborhood at the expense of more compute.  100_000 is usually a good
    ///        number to start with.
    ///    
    ///    beta : Float - Optional
    ///        If provided, beta ~ [0,1] specifes how much to discount node impact as a function of its degree.
    ///        Higher betas discount popular nodes more, biasing toward rarer nodes.  Lower betas
    ///        reinforce popular nodes more.
    ///    
    ///    blend : Float - Optional
    ///        If provided, determines how much the embedding influences the direction of the
    ///        random walk
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    #[pyo3(signature = (restarts, walks, beta=None, blend=None))]
    fn new(restarts: f32, walks: usize, beta: Option<f32>, blend: Option<f32>) -> Self {
        BiasedRandomWalker { restarts, walks, beta, blend }
    }

    /// Simple representation of the BiasedRandomWalker
    pub fn __repr__(&self) -> String {
        format!("BiasedRandomWalker<restarts={}, walks={}, beta={:?}, blend={:?}>", self.restarts, self.walks, self.beta, self.blend)
    }
 
    ///    Performs the random walk with both starting node and bias context.  Further, a rerank
    ///    context can be provided to rerank the final results by yet an additional context.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to perform random walks on
    ///    
    ///    embeddings : NodeEmbeddings
    ///        Set of embeddings which reference nodes within the graph.
    ///    
    ///    node : FQNode
    ///        Fully qualified node: (NodeType, NodeName)
    ///    
    ///    context : Query
    ///        Context, which can be either an embedding or a node lookup, for which to perform
    ///        distances against.  
    ///
    ///    seed : Int - Optional
    ///        If provided, sets the random seed.  Otherwise, uses a global fixed seed.
    ///    
    ///    k : Int - Optional
    ///        If provided, truncates the list to the top K.
    ///    
    ///    rerank_context : Query - Optional
    ///        If provided, reranks the final result set by the rerank context.
    ///    
    ///    filter_type : String or List[String] - Optional
    ///        If provided, only returns nodes that match the provided node type.
    ///    
    ///    
    ///    Returns
    ///    -------
    ///    List[(FQNode, Float)] - Can throw exception
    ///        List of fully qualified nodes and their fractional scores.
    ///        
    #[pyo3(signature = (graph, embeddings, node, context, k=None, seed=None, rerank_context=None, filter_type=None))]
    pub fn walk(
        &self, 
        graph: &Graph,
        embeddings: &NodeEmbeddings,
        node: FQNode, 
        context: &Query,
        k: Option<usize>, 
        seed: Option<u64>, 
        rerank_context: Option<&Query>,
        filter_type: Option<&Bound<'_, PyAny>>
    ) -> PyResult<Vec<(FQNode, f32)>> {
        let node_id = get_node_id(graph.vocab.deref(), node.0, node.1)?;
        let mut grwr = GuidedRWR::new(GSteps::from_restarts(self.restarts)?, self.walks);
        grwr.alpha = self.blend.unwrap_or(grwr.alpha);
        grwr.beta = self.beta.unwrap_or(grwr.beta);
        grwr.seed = seed.unwrap_or(grwr.seed);

        let results = grwr.walk_named(&graph.inner, &embeddings.inner, node_id, &context.query,
                                      rerank_context.map(|q| &q.query))?;

        let fts = convert_filter_type(filter_type)?;
        Ok(graph.vocab.top_k_named(results, k, fts.as_ref()))
    }


}

/// Computes a SparsePPR
#[pyclass]
#[derive(Clone)]
struct SparsePPR {
    ppr: SparsePpr
}

#[pymethods]
impl SparsePPR {

    ///    Creates a Sparse Personalized Page Rank.  Unlike sampling approaches used by
    ///    RandomWalker, this uses a different personalized page rank estimator controllable by a
    ///    provided error.  In general, it's less flexible than sampling based approaches but can
    ///    be substantially faster for graphs with low degree counts.
    ///
    ///    In cases where degree count can be high, can be substantially slower than estimate based
    ///    approaches.
    ///    
    ///    Parameters
    ///    ----------
    ///    restarts : Float
    ///        restarts ~ (0,1), determines the probability a random walk will terminate with
    ///        lower restarts resulting in longer walks.
    ///    
    ///    eps : Float - Optional
    ///        If provided, specifies the tolerable error rate allowed for the estimation.  Default
    ///        is 1e-5.
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    ///    
    #[new]
    #[pyo3(signature = (restarts, eps=None))]
    fn new(restarts: f32, eps: Option<f32>) -> PyResult<Self> {
        Ok(SparsePPR { ppr: SparsePpr::new(restarts, eps.unwrap_or(SparsePpr::DEFAULT_EPS))? })
    }

    /// Simple representation of the SparsePPR
    pub fn __repr__(&self) -> String {
        format!("SparsePPR<restarts={}, eps={}>", self.ppr.restarts(), self.ppr.eps())
    }

    ///    Computes the personalized page rank estimate for a given node
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to perform the PPR on
    ///    
    ///    node : FQNode
    ///        Starting node for PPR.
    ///    
    ///    k : Int - Optional
    ///        If provided, returns only the top K nodes and scores; otherwise provides all.
    ///    
    ///    filter_type : String or List[String] - Optional
    ///        If provided, filters out nodes that do not match the provided filter_type.
    ///    
    ///    Returns
    ///    -------
    ///    List[(FQNode, f32)] - Can throw exception
    ///        List of fully qualified nodes and their fractional scores
    ///    
    #[pyo3(signature = (graph, node, k=None, filter_type=None))]
    pub fn compute(
        &self, 
        graph: &Graph,
        node: FQNode, 
        k: Option<usize>, 
        filter_type: Option<&Bound<'_, PyAny>>
    ) -> PyResult<Vec<(FQNode, f32)>> {

        let node_id = get_node_id(graph.vocab.deref(), node.0, node.1)?;
        let results = self.ppr.compute(graph.graph.as_ref(), node_id);

        let fts = convert_filter_type(filter_type)?;

        Ok(graph.vocab.top_k_named(results, k, fts.as_ref()))
    }

}


/// Type of edge.  Undirected edges internally get converted to two directed edges.
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone,PartialEq)]
pub enum EdgeType {
    Directed,
    Undirected
}

impl From<EdgeType> for crate::graph::EdgeType {
    fn from(e: EdgeType) -> Self {
        match e {
            EdgeType::Directed => crate::graph::EdgeType::Directed,
            EdgeType::Undirected => crate::graph::EdgeType::Undirected
        }
    }
}

/// Allows the user to build a graph incrementally before converting it into a proper CSR graph
#[pyclass]
struct GraphBuilder {
    gb: CoreGraphBuilder
}

#[pymethods]
impl GraphBuilder {
    ///    Creates a new graph builder instance.  This allows for the programatic construction of
    ///    graphs, creating a fully fledged and optimized graph at the end.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    pub fn new() -> Self {
        GraphBuilder { gb: CoreGraphBuilder::new() }
    }
    
    /// Simple representation of the GraphBuilder
    pub fn __repr__(&self) -> String {
        format!("GraphBuilder<Nodes={}, Edges={}>", self.gb.nodes(), self.gb.edges())
    }
 
    ///    Adds an edge to the graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    from_node : FQNode
    ///        Originating node.
    ///    
    ///    to_node : FQNode
    ///        Destination Node
    ///    
    ///    weight : Float
    ///        Associated Edge weight, if application
    ///    
    ///    node_type : EdgeType
    ///        If Directed, only creates the edge in one direction.  If undirected, creates two
    ///        edges from from_node -> to_node and to_node -> from_node, each with the same weight.
    ///    
    pub fn add_edge(
        &mut self, 
        from_node: FQNode, 
        to_node: FQNode,
        weight: f32, 
        node_type: EdgeType
    ) {
        self.gb.add_edge((&from_node.0, &from_node.1), (&to_node.0, &to_node.1), weight, node_type.into());
    }

    ///    Constructs the graph
    ///    
    ///    Returns
    ///    -------
    ///    Graph - Optional
    ///        Creates a Graph for usage.  If no edges have been specified, returns None.
    ///    
    #[pyo3(signature = (deduplicate=None))]
    pub fn build_graph(&mut self, deduplicate: Option<bool>) -> Option<Graph> {
        self.gb.build(deduplicate.unwrap_or(CoreGraphBuilder::DEFAULT_DEDUPLICATE)).map(Graph::from)
    }

}

#[pyclass(from_py_object)]
#[derive(Clone)]
struct LossWeighting {
    loss: EPLW
}

#[pymethods]
impl LossWeighting {

    #[allow(non_snake_case)]
    #[staticmethod]
    pub fn Log() -> Self {
        LossWeighting { loss: EPLW::DegreeLog }
    }

    #[allow(non_snake_case)]
    #[staticmethod]
    pub fn Exponential(weight: f32) -> Self {
        LossWeighting { loss: EPLW::DegreeExponential(weight) }
    }

}

/// Optimizer used by the learners (EmbeddingPropagator, PprRankLearner) to update the feature
/// embeddings.
#[pyclass(name = "Optimizer", from_py_object)]
#[derive(Clone)]
struct OptimizerSpec {
    kind: OptimizerKind
}

#[pymethods]
impl OptimizerSpec {

    ///    Adam.  This is the default.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///    
    #[staticmethod]
    pub fn adam() -> Self {
        OptimizerSpec { kind: OptimizerKind::Adam }
    }

    ///    AdamW: Adam with decoupled weight decay.  At the end of every pass, every feature
    ///    embedding is multiplied by exp(-m * weight_decay), independently of the gradient, where
    ///    m is the learning rate schedule's current value relative to its peak (1 for a constant
    ///    schedule).  The decay per pass is the same for every feature, for batch and epoch
    ///    updates, and at any learning rate.
    ///    
    ///    Parameters
    ///    ----------
    ///    weight_decay : Float - Optional
    ///        Decay rate per pass; must be finite and non-negative.  Default is 0.001, which
    ///        shrinks weights by about 0.1% a pass.
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///    
    #[staticmethod]
    #[pyo3(signature = (weight_decay=None))]
    pub fn adamw(weight_decay: Option<f32>) -> PyResult<Self> {
        Ok(OptimizerSpec { kind: OptimizerKind::adamw(weight_decay.unwrap_or(WeightDecay::DEFAULT))? })
    }

    pub fn __repr__(&self) -> String {
        match self.kind {
            OptimizerKind::Adam => "Optimizer.adam()".into(),
            OptimizerKind::AdamW(wd) => format!("Optimizer.adamw(weight_decay={})", wd.rate())
        }
    }
}

/// A python wrapper for the internal ADT used for defining losses
#[pyclass(from_py_object)]
#[derive(Clone)]
struct EPLoss {
    loss: Loss
}

#[pymethods]
impl EPLoss {

    ///    Uses thresholded Margin loss for Embedding Propagation.  This is equivalent to the loss
    ///    used in the Embedding Propagation paper.
    ///    
    ///    Parameters
    ///    ----------
    ///    gamma : Float
    ///        Threshold for which to ignore distance computation.
    ///    
    ///    negatives : Int - Optional
    ///        If provided, the number of negatives samples to use.  Default is 1
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[staticmethod]
    #[pyo3(signature = (gamma, negatives=None))]
    pub fn margin(gamma: f32, negatives: Option<usize>) -> Self {
        EPLoss { loss: Loss::margin(gamma, negatives.unwrap_or(1)) }
    }

    ///    Uses temperature controlled contrastive loss with cosine similarity for optimization.
    /// 
    ///    Parameters
    ///    ----------
    ///    positive_margin : Float
    ///        Margin threshold for positives.  
    ///    
    ///    negative_margin : Float
    ///        Margin threshold for negatives.  
    ///    
    ///    negatives : Int
    ///        If provided, the number of negatives samples to use.  Default is 1.
    ///     
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[staticmethod]
    pub fn contrastive(positive_margin: f32, negative_margin: f32, negatives: usize) -> Self {
        EPLoss { loss: Loss::contrastive(positive_margin, negative_margin, negatives) }
    }

    ///    Uses the Starspace loss for optimization, as seen in the Starspace paper.
    ///    
    ///    Parameters
    ///    ----------
    ///    gamma : Float
    ///        Margin threshold.  Higher values spend less time optimizing scores which are
    ///        relatively close to the margin
    ///    
    ///    negatives : Int
    ///        If provided, the number of negatives samples to use.  Default is 1.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[staticmethod]
    pub fn starspace(gamma: f32, negatives: usize) -> Self {
        EPLoss { loss: Loss::starspace(gamma, negatives) }
    }

    ///    Optimizes for the NLL of a 1-N classification task.  This is also known as ListNet,
    ///    except with a margin.  Uses dot products for similarity.
    ///    
    ///    Parameters
    ///    ----------
    ///    tau : Float
    ///        Tau serves as the margin threshold parameter
    ///    
    ///    negatives : Int
    ///        If provided, the number of negatives samples to use.  Default is 1.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[staticmethod]
    pub fn rank(tau: f32, negatives: usize) -> Self {
        EPLoss { loss: Loss::rank(tau, negatives) }
    }

    ///    Combines Starspace and RankLoss losses as an aggregate.  Starspace better regulates
    ///    magnitude of embeddings while RankLoss better organizes positive to negative sets.
    ///    
    ///    Parameters
    ///    ----------
    ///    tau : Float
    ///        Serves as the threshold parameter for both StarSpace and RankLoss.
    ///    
    ///    negatives : Int
    ///        If provided, the number of negatives samples to use.  Default is 1.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[staticmethod]
    pub fn rankspace(tau: f32, negatives: usize) -> Self {
        EPLoss { loss: Loss::rankspace(tau, negatives) }
    }

    ///    PPR is an interesting loss.  Unlike the other losses, it constructs the positive node
    ///    embedding via a personalized random walks instead of just the immediate neighbors.  This
    ///    has the effect of learning a smoothed node embedding.
    ///    
    ///    Parameters
    ///    ----------
    ///    gamma : Float
    ///        Margin parameter
    ///    
    ///    negatives : Int
    ///        Number of walks and number of negatives to use for constructing positive and
    ///        negative examples.
    ///    
    ///    restart_p : Float
    ///        Restart probability ~ [0,1]
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[staticmethod]
    pub fn ppr(gamma: f32, negatives: usize, restart_p: f32) -> Self {
        EPLoss { loss: Loss::ppr(gamma, negatives, restart_p) }
    }
    
    /// Simple representation of the GraphBuilder
    pub fn __repr__(&self) -> String {
        format!("EPLoss<{:?}>", self.loss)
    }

}

/// A wrapper for model types

/// The main embedding class.  Flexible with loads of options.
#[pyclass]
struct EmbeddingPropagator {
    ep: EmbeddingPropagation,
    model: FeatureModel
}

#[pymethods]
impl EmbeddingPropagator {
    ///    Instantiates a new EmbeddingPropagator.  This is a fairly complex method and more
    ///    details on many of the parameters are found in the original paper.
    ///    
    ///    Parameters
    ///    ----------
    ///    alpha : Float - Optional
    ///        If provided, the starting learning rate used.  Default is 9e-1.
    ///    
    ///    loss : EPLoss - Optional
    ///        Loss function to use.  This defines both the distance function as well as the loss
    ///        function.  Default is Margin(1, 1).
    ///    
    ///    batch_size : Int - Optional
    ///        Batch size to use.  Higher batch sizes are slower and have fewer update steps but
    ///        offer lower variance gradients.  Default is 50.
    ///    
    ///    dims : Int - Optional
    ///        Embedding dimentions for both features as well node embeddings.  Default is 100.
    ///    
    ///    passes : Int - Optional
    ///        Number of passes to run over the graph.  Default is 100.
    ///    
    ///    seed : Int - Optional
    ///        Random seed to use for optimization.  Default is a global constant.
    ///    
    ///    max_nodes : Int - Optional
    ///        Number of neighbor nodes to use for reconstructing the the node embedding estimate.
    ///        The larger the number, the better the estimate, but is more computationally
    ///        expensive.  These nodes are randomly selected each pass. Default is all.
    ///    
    ///    weighted_neighbor_sampling : Bool - Optional
    ///        When max_nodes subsamples a neighborhood, picks neighbors in proportion to their
    ///        edge weights instead of uniformly.  A weighted sample is averaged with equal weights,
    ///        so combined with weighted_neighbor_averaging the edge weights are counted once, not
    ///        twice.  Has no effect when the whole neighborhood is used.  Default is False.
    ///
    ///    weighted_neighbor_averaging : Bool - Optional
    ///        Reconstructs the node from the edge-weighted mean of its neighbors rather than the
    ///        plain mean.  Default is False.
    ///
    ///    max_features : Int/Float - Optional
    ///        Maximum number of features to use to construct a node embedding.  These features
    ///        will be randomly selected every node construction.  If given a float between (0,1),
    ///        will probabalistically drop out features.  Default is all.
    ///    
    ///    valid_pct : Float - Optional
    ///        Takes a percentage of the nodes in the graph and uses them to measure validation.
    ///        Validation nodes are never anchors but are drawn as negatives like any other node.
    ///        Default is 0.1
    ///    
    ///    hard_negatives : Int - Optional
    ///        Finds hard negatives by performing a random walk in the neighborhood and using it to
    ///        select a negative.  Default is 0
    ///
    ///    nearest_negatives : Int - Optional
    ///        Hard negatives from the embeddings themselves: each batch embeds `negative_pool`
    ///        candidate nodes, and every node adds the `nearest_negatives` candidates nearest its
    ///        reconstruction (other than itself, its own neighbors and, with negative_types,
    ///        types it may not draw) to the loss's random negatives.  Margin and StarSpace
    ///        losses only; can't be combined with hard_negatives.  The GPU trainer's
    ///        hard_negatives.  Default is None.
    ///
    ///    negative_pool : Int - Optional
    ///        Candidate nodes embedded per batch for nearest_negatives.  Default is 2048.
    ///
    ///    negative_types : String - Optional
    ///        Which node types each node type's negatives may be, as
    ///        "query=product;product=query"; types left out may draw any type.  Allowed types are
    ///        drawn in equal shares, however rare.  Default is None (any node).
    ///    
    ///    indicator : Bool - Optional
    ///        Shows a progress bar.  Default is True
    ///    
    ///    attention_heads : Int - Optional
    ///        If provided, pools each node's features with multi-head self-attention instead of
    ///        averaging them: query, key, value and output projections shared by every feature,
    ///        learned alongside the feature embeddings (at `dense_alpha`), the node embedding
    ///        being the features' mean plus the projected mean attention context.  The same
    ///        model as the GPU trainer's attention pooling.  Reconstructions pool each sampled
    ///        neighbor on its own, then average the neighbors.  Each head is dims / heads
    ///        rounded up to a multiple of 8 wide.  After learning, `feature_aggregator()` gives
    ///        the aggregator that embeds nodes the same way.
    ///
    ///        Note: far more expensive than averaging on CPU.
    ///
    ///        Default is None (averaging).
    ///    
    ///    dense_alpha : Float - Optional
    ///        Learning rate of the attention projections, on the same schedule as alpha.
    ///        Default is 1e-3.
    ///    
    ///    noise : Float - Optional
    ///        If added, injects gaussian noise into the gradients to help with generalization.  
    ///
    ///        Default is None.
    ///
    ///    optimizer : Optimizer - Optional
    ///        Optimizer for the feature embeddings, e.g. Optimizer.adamw(0.01).
    ///
    ///        Default is Optimizer.adam().
    ///
    ///    lr_schedule : String - Optional
    ///        "cosine" warms the learning rate up from alpha / 100 over the first 20% of updates,
    ///        then decays it along a cosine back to alpha / 100.  "constant" keeps it at alpha,
    ///        as in the EP paper.
    ///
    ///        Default is "cosine".
    ///
    ///    init : String - Optional
    ///        Initialisation of the feature embeddings when none are passed to learn_features.
    ///        "unit" draws each coordinate from U(-1, 1) and scales the embedding to unit length.
    ///        "glorot" draws each coordinate from U(-l, l) with l = sqrt(6 / (features + dims)),
    ///        as in the EP paper.
    ///
    ///        Default is "unit".
    ///
    ///    update_frequency : String - Optional
    ///        "batch" updates the feature embeddings after every batch.  "epoch" still processes
    ///        nodes in batches, but every batch computes its gradients against the same
    ///        embeddings; the gradients are summed over the pass and applied in one update at its
    ///        end.  That lowers the variance of each update but leaves only `passes` updates, so
    ///        it usually wants a larger alpha or more passes.  It also keeps an extra gradient
    ///        table as large as the feature embeddings.
    ///
    ///        Default is "batch".
    ///
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (alpha=None, loss=None, batch_size=None, dims=None, passes=None, seed=None, max_nodes=None, weighted_neighbor_sampling=None, weighted_neighbor_averaging=None, max_features=None, loss_weighting=None, valid_pct=None, hard_negatives=None, nearest_negatives=None, negative_pool=None, negative_types=None, indicator=None, attention_heads=None, dense_alpha=None, noise=None, optimizer=None, lr_schedule=None, init=None, update_frequency=None, geometry=None, curvature=None, max_tangent_norm=None))]
    pub fn new(
        // Learning rate
        alpha: Option<f32>, 

        // Optimization loss
        loss: Option<EPLoss>,

        // Batch size 
        batch_size: Option<usize>, 

        // Node embedding size
        dims: Option<usize>,

        // Number of passes to run
        passes: Option<usize>,

        // Random seed to use
        seed: Option<u64>,

        // Max neighbors to use for reconstructions
        max_nodes: Option<f32>,

        // How we sample neighbors
        weighted_neighbor_sampling: Option<bool>,

        // How we blend neighbors during reconstruction
        weighted_neighbor_averaging: Option<bool>,

        // Max features to use for optimization
        max_features: Option<f32>,

        // How to weight the loss in the graph
        loss_weighting: Option<LossWeighting>,

        // Percentage of nodes to use for validation
        valid_pct: Option<f32>,

        // Number of hard negatives, produced from random walks.  The quality of these deeply
        // depend on the quality of the graph
        hard_negatives: Option<usize>,

        // Nearest-in-pool hard negatives, and the per-batch pool they're drawn from
        nearest_negatives: Option<usize>,
        negative_pool: Option<usize>,

        // Node types each anchor type's negatives may be: "query=product;product=query"
        negative_types: Option<String>,

        // Whether to have a pretty indicator.
        indicator: Option<bool>,

        // Attention heads; None for the averaged model
        attention_heads: Option<usize>,

        // Learning rate of attention's projections
        dense_alpha: Option<f32>,

        // Use gradient noise where we sample from the normal distribution and blend with `noise`
        noise: Option<f32>,

        // Optimizer for the feature embeddings
        optimizer: Option<OptimizerSpec>,

        // Learning rate schedule: "cosine" or "constant"
        lr_schedule: Option<String>,

        // Feature embedding initialisation: "unit" or "glorot"
        init: Option<String>,

        // When to update the feature embeddings: "batch" or "epoch"
        update_frequency: Option<String>,

        // The embeddings' space: "euclidean" or "poincare"
        geometry: Option<String>,

        // Poincaré ball curvature magnitude
        curvature: Option<f32>,

        // Poincaré: clip pooled tangent vectors to this norm before the map
        max_tangent_norm: Option<f32>
    ) -> PyResult<Self> {
        let d = EmbeddingPropagation::default();
        let lr_schedule = lr_schedule.map(|v| v.parse()).transpose()?.unwrap_or(d.lr_schedule);
        let init = init.map(|v| v.parse()).transpose()?.unwrap_or(d.init);
        let update_frequency = update_frequency.map(|v| v.parse()).transpose()?.unwrap_or(d.update_frequency);
        let hard = match (hard_negatives.filter(|n| *n > 0), nearest_negatives) {
            (Some(_), Some(_)) => return Err(PyValueError::new_err(
                "hard_negatives (random walks) and nearest_negatives can't be combined")),
            (Some(n), None) => HardNegatives::RandomWalk(n),
            (None, Some(k)) => HardNegatives::Nearest(NearestNegatives::new(k, negative_pool.unwrap_or(2048))?),
            (None, None) if negative_pool.is_some() => return Err(PyValueError::new_err(
                "negative_pool applies only with nearest_negatives")),
            (None, None) => d.hard_negatives
        };
        let negative_types = negative_types.map(|t| t.parse::<NegativeTypes>()).transpose()?;
        let ep = EmbeddingPropagation {
            alpha: alpha.unwrap_or(d.alpha),
            batch_size: batch_size.unwrap_or(d.batch_size),
            d_model: dims.unwrap_or(d.d_model),
            passes: passes.unwrap_or(d.passes),
            loss: loss.map(|l|l.loss).unwrap_or(d.loss),
            hard_negatives: hard,
            negative_types,
            loss_weighting: loss_weighting.map(|lw| lw.loss).unwrap_or(d.loss_weighting),
            valid_pct: valid_pct.unwrap_or(d.valid_pct),
            seed: seed.unwrap_or(d.seed),
            indicator: indicator.unwrap_or(d.indicator),
            noise: noise.unwrap_or(d.noise),
            optimizer: optimizer.map(|o| o.kind).unwrap_or(d.optimizer),
            lr_schedule,
            init,
            update_frequency,
            dense_alpha: dense_alpha.unwrap_or(d.dense_alpha),
            geometry: Geometry::new(geometry.as_deref().unwrap_or("euclidean"), curvature, max_tangent_norm)?
        };
        ep.validate()?;

        let wns = weighted_neighbor_sampling.unwrap_or(false);
        let wna = weighted_neighbor_averaging.unwrap_or(false);
        let max_features = max_features
            .map(|mf| Sample::new(mf))
            .unwrap_or(Ok(Sample::All))
            .map_err(|_err| PyValueError::new_err("max_features must be either None, or (0, N)"))?;

        let max_nodes = max_nodes 
            .map(|mn| Sample::new(mn))
            .unwrap_or(Ok(Sample::All))
            .map_err(|_err| PyValueError::new_err("max_nodes must be either None, or (0, N)"))?;

        let model = FeatureModel::new(attention_heads, max_features, max_nodes, wns, wna)?;

        Ok(EmbeddingPropagator{ ep, model })
    }

    ///    Learns the features from a given graph
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to learn against.
    ///    
    ///    features : FeatureSet
    ///        FeatureSet for nodes in the graph
    ///    
    ///    feature_embeddings : mut NodeEmbeddings - Optional
    ///        If not provided, creates a new randomized feature_embedding set.
    ///    
    ///    aggregator : FeatureAggregator - Optional
    ///        Attention models only: continue from these attention weights (for example a GPU
    ///        trained model's) rather than fresh ones, or the ones the last call learned.  Must
    ///        have the model's heads and dims.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        A mapping from features -> embedding.  With attention, `feature_aggregator()`
    ///        then gives the learned weights.
    ///    
    #[pyo3(signature = (graph, features, feature_embeddings=None, aggregator=None))]
    pub fn learn_features(
        &mut self, 
        graph: &Graph, 
        features: &mut FeatureSet,
        feature_embeddings: Option<&mut NodeEmbeddings>,
        aggregator: Option<&FeatureAggregator>
    ) -> PyResult<NodeEmbeddings> {

        if let Some(agg) = aggregator {
            // Before take_warm_start, which moves the caller's embeddings out.
            self.model.warm_start_from(&agg.agg, self.ep.d_model)?;
        }
        let warm_start = take_warm_start(&graph.inner, &mut features.inner, feature_embeddings)?;
        let learned = self.model.learn_features(&self.ep, &graph.inner, &mut features.inner, warm_start)?;
        Ok(NodeEmbeddings::from(learned))

    }

    ///    The aggregator that embeds nodes as the model does: `Averaged` for the averaged model,
    ///    and for attention its learned weights, which it has once learn_features has run (or
    ///    been warm-started).  Save it to embed new nodes later with a NodeEmbedder.
    pub fn feature_aggregator(&self) -> PyResult<FeatureAggregator> {
        self.model.aggregator().map(|agg| FeatureAggregator { agg: agg.with_geometry(self.ep.geometry) })
            .ok_or_else(|| PyValueError::new_err("the attention model has no weights until learn_features runs"))
    }
    
    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("{:?}", self.ep)
    }

}

#[pyclass(from_py_object)]
#[derive(Clone,Default)]
pub struct FeatureNamespace(CoreFeatureNamespace);

#[pymethods]
impl FeatureNamespace {
    #[staticmethod]
    pub fn single(ns: String) -> Self {
        FeatureNamespace(CoreFeatureNamespace::single(ns))
    }

    #[staticmethod]
    pub fn node_type() -> Self {
        FeatureNamespace(CoreFeatureNamespace::node_type())
    }

    #[staticmethod]
    pub fn prefix(delim: String) -> PyResult<Self> {
        Ok(FeatureNamespace(CoreFeatureNamespace::prefix(delim)?))
    }

    ///    Each token becomes two features: one of its node's type and one of type `shared`, the
    ///    same for every node type, so a word in a query and in a product title share a feature
    ///    as well as having their own.  `shared` can't be "node", empty, or a node type.
    #[staticmethod]
    pub fn node_type_and_shared(shared: String) -> PyResult<Self> {
        Ok(FeatureNamespace(CoreFeatureNamespace::node_type_and_shared(shared)?))
    }

}

/// Defines the FeatureSet class, which allows setting discrete features for a node
#[pyclass]
pub struct FeatureSet {
    inner: CoreFeatureSet
}

impl From<CoreFeatureSet> for FeatureSet {
    fn from(inner: CoreFeatureSet) -> Self {
        FeatureSet { inner }
    }
}

impl Deref for FeatureSet {
    type Target = CoreFeatureSet;
    fn deref(&self) -> &CoreFeatureSet {
        &self.inner
    }
}

impl std::ops::DerefMut for FeatureSet {
    fn deref_mut(&mut self) -> &mut CoreFeatureSet {
        &mut self.inner
    }
}

#[pymethods]
impl FeatureSet {

    ///    Creates a FeatureSet tied to a graph.  We do this to minimize duplicate vocabularies and
    ///    guaranteed 1:1 mapping of nodes to features
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to construct FeatureSet for
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    ///    
    #[staticmethod]
    pub fn new_from_graph(graph: &Graph) -> PyResult<Self> {
        Ok(FeatureSet::from(CoreFeatureSet::from_graph(&graph.inner)))
    }

    ///    Loads a feature set from file.  This is less memory efficient than using
    ///    `new_from_graph`.
    ///    
    ///    Parameters
    ///    ----------
    ///    path : String
    ///        Path to load features from.
    ///    
    ///    namespace : FeatureNamespace - Optional
    ///        The namespace features are keyed under: FeatureNamespace.single(name) puts every
    ///        feature under `name`, FeatureNamespace.node_type() under its node's type.  Default
    ///        is FeatureNamespace.single("feat").
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    ///    
    #[staticmethod]
    #[pyo3(signature = (path, namespace=None))]
    pub fn new_from_file(
        path: String, 
        namespace: Option<FeatureNamespace>
    ) -> PyResult<Self> {
        Ok(FeatureSet::from(CoreFeatureSet::from_file(&path, &namespace.unwrap_or_default().0)?))
    }

    ///    Sets the features for a Node.
    ///    
    ///    Parameters
    ///    ----------
    ///    node : FQNode
    ///        Fully qualified Node.
    ///    
    ///    features : List[(String, String)]
    ///        Features to set for this node.
    ///    
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    ///        
    ///    
    pub fn set_features(
        &mut self, 
        node: FQNode, 
        features: Vec<(String, String)>
    ) -> PyResult<()> {
        Ok(self.inner.set_features(&node.0, &node.1, features.into_iter())?)
    }

    ///    Retrieves the set of features defined for a node.
    ///    
    ///    Parameters
    ///    ----------
    ///    node : FQNode
    ///        Fully qualified Node.
    ///    
    ///    Returns
    ///    -------
    ///    List[(String, String)] - Can throw exception
    ///        Set of features specified for node
    ///    
    pub fn get_features(
        &self, 
        node: FQNode
    ) -> PyResult<Vec<(String,String)>> {
        Ok(self.inner.get_features(&node.0, &node.1)?)
    }

    ///    Loads a file defining fully qualified nodes to features into a feature set.
    ///    
    ///    Parameters
    ///    ----------
    ///    path : String
    ///        Path point to features definitions.
    ///
    ///    f_ns : FeatureNamespace - optional
    ///        How to construct a feature namespace from a given token.  Default is Static("feat")
    ///    
    ///    dedup : Bool - optional
    ///        Keep only the first occurrence of each feature on a node, so a word repeated on a
    ///        line counts once.  Default False: repeats count every time.
    ///    
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    ///        
    ///    
    #[pyo3(signature = (path, f_ns=None, dedup=false))]
    pub fn load_into(
        &mut self,
        py: Python<'_>,
        path: String,
        f_ns: Option<FeatureNamespace>,
        dedup: bool
    ) -> PyResult<()> {
        let ns = f_ns.unwrap_or_default().0;
        let options = crate::feature_store::LoadOptions { dedup };
        let inner = &mut self.inner;
        Ok(py.detach(|| inner.load_into_with(&path, &ns, &options))?)
    }

    ///    Gives every node without features a feature of its own, ("node", "<node id>"), as
    ///    embedding requires.  Learning does this itself.
    pub fn fill_missing_nodes(&mut self) {
        self.inner.fill_missing_nodes()
    }

    ///    Every node's features as flat arrays, for numpy.
    ///    
    ///    Returns
    ///    -------
    ///    (bytearray, bytearray)
    ///        Offsets (nodes + 1 int64s; node v's features are ids[offsets[v]:offsets[v + 1]])
    ///        and feature ids (int64), indexing `feature_keys()`.
    ///    
    pub fn csr<'py>(&self, py: Python<'py>) -> (Bound<'py, PyByteArray>, Bound<'py, PyByteArray>) {
        let (offsets, ids) = self.inner.store().csr();
        (i64_bytes(py, &offsets), i64_bytes(py, &ids))
    }

    ///    Every feature's (type, name), in feature id order.
    pub fn feature_keys(&self) -> Vec<(String, String)> {
        self.inner.store().get_vocab().iter().map(|(t, n)| (t.to_string(), n.to_string())).collect()
    }

    ///    Returns the number of nodes in the feature set.
    ///    
    ///    Returns
    ///    -------
    ///    Int
    ///    
    pub fn nodes(&self) -> usize {
        self.vocab.len()
    }

    ///    Returns the number of unique features defined in the featureset
    ///    
    ///    Returns
    ///    -------
    ///    Int
    ///        
    ///    
    pub fn num_features(&self) -> usize {
        self.features.num_features()
    }

    ///    Iterator over fully qualified nodes.
    ///    
    ///    Returns
    ///    -------
    ///    VocabIterator
    ///        
    ///    
    pub fn vocab(&self) -> VocabIterator {
        VocabIterator::new(self.vocab.clone())
    }

    ///    Returns a new featureset with only features greater than `count`.
    ///    
    ///    Parameters
    ///    ----------
    ///    count : Int
    ///        Filtering threshhold.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    pub fn prune_min_count(&self, count: usize) -> Self {
        FeatureSet::from(self.inner.prune_min_count(count))
    }

    ///    Returns the FQN for the feature at feature_id.
    ///    
    ///    Parameters
    ///    ----------
    ///    idx : isize
    ///        Internal index.
    ///    
    ///    Returns
    ///    -------
    ///    (FQNode) - Can throw exception
    ///        
    ///    
    pub fn __getitem__(&self, idx: isize) -> PyResult<FQNode> {
        resolve_index(idx, self.inner.num_features())
            .and_then(|idx| self.inner.feature_name(idx))
            .ok_or_else(|| PyIndexError::new_err("Feature index out of range for FeatureSet!"))
    }

    
    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("FeatureSet<Nodes={},UniqueFeatures={}>", self.vocab.len(), self.features.num_features())
    }

}

/// Propagates features within a feature set, using a graph to find neighbors.
#[pyclass]
pub struct FeaturePropagator {
    /// Max number of features for each node
    k: usize,

    /// Filters out feature which don't meet the minimum feature count
    threshold: f32,

    /// Number of passes to run.  In practice, this should be pretty small.
    max_iters: usize
}

#[pymethods]
impl FeaturePropagator {
    ///    Uses a limited form of propagation to fill in FeatureSets where node features are
    ///    missing.  Of limited value in many cases but can be helpful for extremely large graphs
    ///    in some cases.
    ///    
    ///    Parameters
    ///    ----------
    ///    k : Int
    ///        Max number of nodes to use.
    ///    
    ///    threshold : Float - Optional
    ///        if the count / norm is less than threshold, filters out the feature.  Default is 0.
    ///    
    ///    max_iters : Int - Optional
    ///        Number of passes to run.  Default is 20.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (k, threshold=None, max_iters=None))]
    pub fn new(k: usize, threshold: Option<f32>, max_iters: Option<usize>) -> Self {
        FeaturePropagator { 
            k: k, 
            threshold: threshold.unwrap_or(PROPAGATION_THRESHOLD),
            max_iters: max_iters.unwrap_or(PROPAGATION_MAX_ITERS)
        }
    }
    
    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("FeaturePropagator<k={},threshold={},max_iters={}>", self.k, self.threshold, self.max_iters)
    }

    ///    Propagates features throughout the graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to propagate.
    ///    
    ///    features : mut FeatureSet
    ///        Features to modify.
    ///    
    pub fn propagate(&self,
        graph: &Graph,
        features: &mut FeatureSet
    ) -> PyResult<()> {
        Ok(features.inner.propagate(&graph.inner, self.k, self.threshold, self.max_iters)?)
    }

}

/// After we train a set of features using EP, we need to use an aggregator to take a set of
/// features and glue them into a new NodeEmbedding

/// This constructs node embeddings based on the AggregatorType and a set of FeatureEmbeddings.
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct FeatureAggregator {
    agg: CoreFeatureAggregator
}

#[pymethods]
impl FeatureAggregator {

    ///    Averages features together to create node embeddings.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[allow(non_snake_case)]
    #[staticmethod]
    pub fn Averaged() -> Self {
        FeatureAggregator { agg: CoreFeatureAggregator::averaged() }
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("FeatureAggregator<{}>", self.agg)
    }

    ///    The same pooling, mapping pooled vectors into `geometry`: "euclidean", or "poincare"
    ///    with its curvature (default 1) and optional max_tangent_norm, as the model was trained.
    ///    Node embeddings then come out as points of the Poincaré ball; compare them with
    ///    PoincareDistance(curvature).
    #[pyo3(signature = (geometry, curvature=None, max_tangent_norm=None))]
    pub fn with_geometry(&self, geometry: &str, curvature: Option<f32>, max_tangent_norm: Option<f32>) -> PyResult<Self> {
        Ok(FeatureAggregator { agg: self.agg.clone().with_geometry(Geometry::new(geometry, curvature, max_tangent_norm)?) })
    }

    ///    The geometry node embeddings are mapped into: "euclidean" or "poincare".
    #[getter]
    pub fn geometry(&self) -> &'static str {
        self.agg.geometry().name()
    }

    ///    The Poincaré ball's curvature, or None in Euclidean space.
    #[getter]
    pub fn curvature(&self) -> Option<f32> {
        match self.agg.geometry() {
            Geometry::Poincare(ball) => Some(ball.curvature().value()),
            Geometry::Euclidean => None
        }
    }

    ///    Attention pooling with trained weights: multi-head self-attention over a node's
    ///    feature embeddings, with query/key/value and output projections shared by every
    ///    feature.  A node's embedding is the mean of its feature embeddings plus the output
    ///    projection of the mean attention context.  Usually loaded from a file written by EP's
    ///    attention model or the GPU trainer (`FeatureAggregator.load`); this builds one from
    ///    the raw weights.
    ///    
    ///    Parameters
    ///    ----------
    ///    dims : Int
    ///        Width of the feature (and node) embeddings.
    ///    
    ///    heads : Int
    ///        Number of attention heads.
    ///    
    ///    head_dims : Int
    ///        Width of each head.
    ///    
    ///    qkv : List[Float]
    ///        The query, key and value projections, (3 * heads * head_dims) x dims row-major:
    ///        rows are the query heads, then the key heads, then the value heads.
    ///    
    ///    out : List[Float]
    ///        The output projection, dims x (heads * head_dims) row-major.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[allow(non_snake_case)]
    #[staticmethod]
    pub fn Attention(dims: usize, heads: usize, head_dims: usize, qkv: Vec<f32>, out: Vec<f32>) -> PyResult<Self> {
        let weights = AttentionWeights::new(dims, heads, head_dims, qkv, out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(FeatureAggregator { agg: CoreFeatureAggregator::attention(weights) })
    }

    ///    Uses weights derived from feature frequency to bias node embeddings to rarer features.
    ///    
    ///    Parameters
    ///    ----------
    ///    alpha : Float
    ///        Amount to bias weights.
    ///    
    ///    fs : FeatureSet
    ///        FeatureSet to learn weights from, using unigram probability.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[allow(non_snake_case)]
    #[staticmethod]
    pub fn Weighted(alpha: f32, fs: &FeatureSet) -> Self {
        FeatureAggregator { agg: CoreFeatureAggregator::weighted(alpha, &fs.inner) }
    }

    ///    Write the Aggregator to disk.  Stores any learned parameter, such as from Weighted, in
    ///    the data format
    ///    
    ///    Parameters
    ///    ----------
    ///    path : str
    ///        Path to write aggregator to.
    ///    
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    ///        
    ///    
    pub fn save(&self, path: &str) -> PyResult<()> {
        Ok(self.agg.save(path)?)
    }

    ///    Loads an Aggregator from file.
    ///    
    ///    Parameters
    ///    ----------
    ///    path : String
    ///        Path to the serialized aggregator.
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    ///    
    #[staticmethod]
    pub fn load(path: String) -> PyResult<Self> {
        Ok(FeatureAggregator { agg: CoreFeatureAggregator::load(&path)? })
    }


}

/// Finally, a node embedder.  This wraps the FeatureAggregator because who doesn't like more
/// indirection?
#[pyclass]
pub struct NodeEmbedder {
    feat_agg: FeatureAggregator,
    embedder: CoreNodeEmbedder
}

#[pymethods]
impl NodeEmbedder {
    ///    Creates a new Embedder which takes a FeatureSet and Feature embeddings to construct a
    ///    node embeddings.
    ///    
    ///    Parameters
    ///    ----------
    ///    feat_agg : FeatureAggregator
    ///        Feature aggregator method to use.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    pub fn new(feat_agg: FeatureAggregator) -> Self {
        let embedder = CoreNodeEmbedder::new(feat_agg.agg.clone());
        NodeEmbedder { feat_agg, embedder }
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("NodeEmbedder<aggregator={}>", self.feat_agg.__repr__())
    }

    ///    Embeds a full feature set into an set of Embeddings.
    ///    
    ///    Parameters
    ///    ----------
    ///    feat_set : FeatureSet
    ///        Feature set to embed.
    ///    
    ///    feature_embeddings : NodeEmbeddings
    ///        Feature embeddings.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        
    ///    
    pub fn embed_feature_set(
        &self, 
        feat_set: &FeatureSet, 
        feature_embeddings: &NodeEmbeddings,
    ) -> PyResult<NodeEmbeddings> {
        Ok(NodeEmbeddings::from(self.embedder.embed_feature_set(&feat_set.inner, &feature_embeddings.inner)?))
    }

    ///    Embeds an adhoc feature set into an embedding.
    ///    
    ///    Parameters
    ///    ----------
    ///    features : List[FQNode]
    ///        List of fully qualified features to embed.  Usually 'feat' is the type.
    ///    
    ///    feature_embeddings : NodeEmbeddings
    ///        Feature embeddings.
    ///    
    ///    strict : Bool - Optional
    ///        If true, requires all features to exist in the embedding or throws an error.  If
    ///        false, will create an embedding only from such features that are defined.  
    ///
    ///        Default is True.
    ///    
    ///    Returns
    ///    -------
    ///    List[Float] - Can throw exception
    ///        Embedding
    ///    
    #[pyo3(signature = (features, feature_embeddings, strict=None))]
    pub fn embed_adhoc(
        &self, 
        features: Vec<FQNode>,
        feature_embeddings: &NodeEmbeddings,
        strict: Option<bool>
    ) -> PyResult<Vec<f32>> {
        Ok(self.embedder.embed_adhoc(&features, &feature_embeddings.inner,
                                     strict.unwrap_or(CoreNodeEmbedder::DEFAULT_STRICT))?)
    }

    ///    Same as embed_adhoc but with multiple feature sets.
    ///    
    ///    Parameters
    ///    ----------
    ///    features_set : List[List[FQNode]]
    ///        Adhoc feature sets to use.
    ///    
    ///    feature_embeddings : NodeEmbeddings
    ///        Feature embeddings.
    ///        
    ///    
    ///    strict : Bool - Optional
    ///        If true, requires all features to exist in the embedding or throws an error.  If
    ///        false, will create an embedding only from such features that are defined.  
    ///
    ///        Default is True.
    ///        
    ///    
    ///    Returns
    ///    -------
    ///    List[List[Float]] - Can throw exception
    ///        
    ///    
    #[pyo3(signature = (features_set, feature_embeddings, strict=None))]
    pub fn bulk_embed_adhoc(&self, 
        features_set: Vec<Vec<FQNode>>,
        feature_embeddings: &NodeEmbeddings,
        strict: Option<bool>
    ) -> PyResult<Vec<Vec<f32>>> {
        Ok(self.embedder.bulk_embed_adhoc(&features_set, &feature_embeddings.inner,
                                          strict.unwrap_or(CoreNodeEmbedder::DEFAULT_STRICT))?)
    }

}

/// Struct for defining ALT embeddings
#[pyclass]
struct DistanceEmbedder {
    embedder: CoreDistanceEmbedder
}

#[pymethods]
impl DistanceEmbedder {
    ///    Creates a Distance embedding.  Distance embedding uses a method called landmark
    ///    triangulation to compute a "Distance" embedding.  The procedure works as follows:
    ///
    ///    1. Select K landmarks.
    ///    2. Compute the distance from each of those landmarks to every node in the graph.
    ///    3. Create an embedding which is the distance for each node.
    ///    4. Compute distances between modes using an algorithm called ALT (A* landmark
    ///       triangulation).
    ///
    ///    It's very fast and can encode useful properties of a graph, but does require a fully
    ///    connected graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    n_landmarks : Int
    ///        Number of landmarks to use.  The larger the landmark size, the greater the fidelity
    ///        of the embedding.
    ///    
    ///    seed : Int - Optional
    ///        If provided, randomly selects landmarks randomly rather than using the top K
    ///        landmarks by degree.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (n_landmarks, seed=None))]
    pub fn new(n_landmarks: usize, seed: Option<u64>) -> Self {
        DistanceEmbedder { embedder: CoreDistanceEmbedder::new(n_landmarks, seed) }
    }
    
    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("DistanceEmbedder<landmarks={:?}, n_landmarks={}>", self.embedder.landmarks, self.embedder.n_landmarks)
    }


    ///    Learns distance embeddings for a graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to learn distance embeddings.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        Embedding set, using the Distance.ALT method for similarity.
    ///    
    pub fn learn(&self, graph: &Graph) -> PyResult<NodeEmbeddings> {
        Ok(NodeEmbeddings::from(self.embedder.learn(&graph.inner)?))
    }
}

/// Struct for learning Clustered LPA embeddings.  Uses Hamming Distance for equivalence.
#[pyclass]
struct ClusterLPAEmbedder{
    lpa: ClusterLpa,
    /// As given, for the repr.
    seed: Option<u64>
}

#[pymethods]
impl ClusterLPAEmbedder {
    ///    Creates a ClusterLPAEmbedder.
    ///
    ///    ClusterLPAEmbedder runs the LPA algoritm K times with different random seeds and creates
    ///    a HammingDistance NodeEmbedding set.  Very fast.
    ///    
    ///    Parameters
    ///    ----------
    ///    k : Int
    ///        Number of dimensions in NodeEmbeddings.
    ///    
    ///    passes : Int
    ///        Number of passes to run LPA.
    ///    
    ///    seed : Int - Optional
    ///        If provide, use the provided seed.  Default is global seed.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (k, passes, seed=None))]
    pub fn new(k: usize, passes: usize, seed: Option<u64>) -> Self {
        let d = ClusterLpa::new(k, passes);
        ClusterLPAEmbedder { lpa: ClusterLpa { seed: seed.unwrap_or(d.seed), ..d }, seed }
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("ClusterLPAEmbedder<k={}, passes={}, seed={:?}>", self.lpa.k, self.lpa.passes, self.seed)
    }


    ///    Learns NodeEmebddings on the provided graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to use.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        Set of NodeEmbeddings with Distance.Hamming.
    ///    
    pub fn learn(&self, graph: &Graph) -> PyResult<NodeEmbeddings> {
        Ok(NodeEmbeddings::from(self.lpa.learn(&graph.inner)?))
    }
}

#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone,Copy,PartialEq)]
pub enum ListenerRule {
    Best,
    Probabilistic
}

/// Struct for learning Speaker-Listener multi-cluster embeddings.  Uses Hamming Distance for
/// distance.
#[pyclass]
struct SLPAEmbedder {
    slpa: Slpa,
    /// As given, for the repr.
    seed: Option<u64>
}

#[pymethods]
impl SLPAEmbedder {
    ///    Creates a Speaker-Listener multi-cluster embedder.  Somewhat better than clustering LPA
    ///    by allowing overlapping communities in a more principaled way.
    ///    
    ///    Parameters
    ///    ----------
    ///    t : Int
    ///        Number of passes to run.
    ///    
    ///    threshold : Int
    ///        Filtering threshold: clusters which have a weight less than threshold are truncated.
    ///
    ///    memory_size : Int - Optional
    ///        Each node has a memory of memory_size.  If memory_size is smaller than t, overwrites
    ///        history.
    ///
    ///    rule : 
    ///    
    ///    seed : Int - Optional
    ///        If provided, use this seed.  Default is global seed.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (t, threshold, memory_size=None, rule=None, seed=None))]
    pub fn new(
        t: usize, 
        threshold: usize, 
        memory_size: Option<usize>, 
        rule: Option<ListenerRule>,
        seed: Option<u64>
    ) -> Self {
        use crate::algos::slpa::{ListenerRule as SLR};
        let d = Slpa::new(t, threshold);
        let rule = match rule {
            Some(ListenerRule::Best) => SLR::Best,
            Some(ListenerRule::Probabilistic) => SLR::Probabilistic,
            None => d.rule
        };
        let slpa = Slpa {
            rule,
            memory_size: memory_size.unwrap_or(d.memory_size),
            seed: seed.unwrap_or(d.seed),
            ..d
        };
        SLPAEmbedder { slpa, seed }
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("SLPAEmbedder<t={}, threshold={}, seed={:?}>", self.slpa.t, self.slpa.threshold, self.seed)
    }

    ///    Learn SLPA Embeddings
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to learn embeddings.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        
    ///    
    pub fn learn(&self, graph: &Graph) -> PyResult<NodeEmbeddings> {
        Ok(NodeEmbeddings::from(self.slpa.learn(&graph.inner)?))
    }

}

/// Computes the PageRank for all nodes in the graph.
#[pyclass]
struct PageRank {
    iterations: usize,
    damping: f64, 
    eps: f64
}

#[pymethods]
impl PageRank {
    ///    Initializes a PageRank struct.  It uses the power iteration approach for learning
    ///    results.
    ///    
    ///    Parameters
    ///    ----------
    ///    iterations : Int
    ///        Number of iterations to run the PageRank algorithm.
    ///    
    ///    damping : Float - Optional
    ///        If provided, sets the restart probability to (1 - damping).  Higher Damping leads to
    ///        more global stationary distributions.  Lower damping preserves more local structure.
    ///
    ///        Default is 0.85
    ///    
    ///    eps : Float - Optional
    ///        Early termination if the page rank scores are less than EPS.  Default is 1e-5.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (iterations, damping=None, eps=None))]
    pub fn new(iterations: usize, damping: Option<f64>, eps: Option<f64>) -> Self {
        let d = crate::algos::pagerank::PageRank::with_iterations(iterations);
        PageRank { iterations, damping: damping.unwrap_or(d.damping()), eps: eps.unwrap_or(d.eps()) }
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("PageRank<iterations={}, damping={}, eps={}>", self.iterations, self.damping, self.eps)
    }

    ///    Computes PageRank on a graph
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to use.
    ///    
    ///    indicator : Bool - Optional
    ///        If provided, uses an indicator.  Default is True
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        NodeEmbeddings of dimension=1, where the value is the page rank score.
    ///    
    #[pyo3(signature = (graph, indicator=None))]
    pub fn learn(&self, graph: &Graph, indicator: Option<bool>) -> NodeEmbeddings {
        let page_rank = crate::algos::pagerank::PageRank::new(self.iterations, self.damping, self.eps);
        NodeEmbeddings::from(page_rank.learn(&graph.inner, indicator.unwrap_or(true)))
    }

}



/// Wrapper for EmbeddingStore.
#[pyclass]
pub struct NodeEmbeddings {
    inner: CoreNodeEmbeddings
}

impl From<CoreNodeEmbeddings> for NodeEmbeddings {
    fn from(inner: CoreNodeEmbeddings) -> Self {
        NodeEmbeddings { inner }
    }
}

impl Deref for NodeEmbeddings {
    type Target = CoreNodeEmbeddings;
    fn deref(&self) -> &CoreNodeEmbeddings {
        &self.inner
    }
}

impl std::ops::DerefMut for NodeEmbeddings {
    fn deref_mut(&mut self) -> &mut CoreNodeEmbeddings {
        &mut self.inner
    }
}

#[pymethods]
impl NodeEmbeddings {
    ///    Creates a NodeEmbedding set from a given graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to use.
    ///    
    ///    dims : Int
    ///        Number of dimensions for each embedding.
    ///    
    ///    distance : Distance
    ///        Distance metric for computing distances.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    pub fn new(graph: &Graph, dims: usize, distance: AnyDistance) -> Self {
        NodeEmbeddings::from(CoreNodeEmbeddings::zeros(graph.vocab.clone(), dims, distance.to_edist()))
    }

    #[staticmethod]
    pub fn new_from_list(
        list: Vec<((String, String), Vec<f32>)>, 
        distance: AnyDistance
    ) -> PyResult<Self> {
        Ok(NodeEmbeddings::from(CoreNodeEmbeddings::from_list(list, distance.to_edist())?))
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("NodeEmbeddings<Nodes={}, Dims={}, Distance={:?}>", self.embeddings.len(), 
                self.embeddings.dims(), self.embeddings.distance())
    }

    ///    Checks if a Node exists within the NodeEmbeddings.
    ///    
    ///    Parameters
    ///    ----------
    ///    node : FQNode
    ///        Fully qualified node.
    ///    
    ///    Returns
    ///    -------
    ///    Bool
    ///        True if it exists, False otherwise.
    ///    
    pub fn contains(&self, node: FQNode) -> bool {
        self.inner.contains(&node.0, &node.1)
    }

    ///    Returns the Embedding defined for a fully qualified Node.
    ///     
    ///    Parameters
    ///    ----------
    ///    node : FQNode
    ///        Fully qualified Node
    ///    
    ///    Returns
    ///    -------
    ///    List[Float] - Can throw exception
    ///        Embedding associated with the Node
    ///    
    pub fn get_embedding(&mut self, node: FQNode) -> PyResult<Vec<f32>> {
        Ok(self.inner.get_embedding(&node.0, &node.1)?.to_vec())
    }

    ///    Sets the given embedding.
    ///    
    ///    Parameters
    ///    ----------
    ///    node : FQNode
    ///        Fully qualified Node
    ///    
    ///    embedding : List[Float]
    ///        Embedding to set it to.
    ///    
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    ///        
    ///    
    pub fn set_embedding(&mut self, node: FQNode, embedding: Vec<f32>) -> PyResult<()> {
        Ok(self.inner.set_embedding(&node.0, &node.1, &embedding)?)
    }

    ///    Iterates over the Nodes defined in the NodeEmbeddings.
    ///    
    ///    Returns
    ///    -------
    ///    VocabIterator
    ///        
    ///    
    pub fn vocab(&self) -> VocabIterator {
        VocabIterator::new(self.vocab.clone())
    }

    pub fn get_distance(&self) -> AnyDistance {
        Distance::from_edist(self.embeddings.distance())
    }

    ///    Using a provided embedding, finds the nearest K neighbors to that embedding.
    ///    
    ///    Parameters
    ///    ----------
    ///    emb : List[Float]
    ///        Embedding to nearest neighbor
    ///    
    ///    k : Int
    ///        Top K items to return
    ///    
    ///    filter_type : String or List[String] - Optional
    ///        If provided, filters out nodes that don't match the filter_type
    ///    
    ///    Returns
    ///    -------
    ///    List[(FQNode, f32)]
    ///        Set of fully qualified nodes and distances.
    ///    
    #[pyo3(signature = (emb, k, filter_type=None))]
    pub fn nearest_neighbor(
        &self, 
        emb: Vec<f32>, 
        k: usize,
        filter_type: Option<&Bound<'_, PyAny>>
    ) -> PyResult<Vec<(FQNode, f32)>> {
        let fts = convert_filter_type(filter_type)?;
        let dists = self.inner.nearest_neighbor(&emb, k, fts.as_ref());
        Ok(self.vocab.name_distances(dists))
    }

    ///    Returns the number of dimensions for an embedding.
    ///    
    ///    Returns
    ///    -------
    ///    Int
    ///        
    ///    
    pub fn dims(&self) -> usize {
        self.embeddings.dims()
    }

    ///    Returns the number of nodes in the embedding set.
    ///    
    ///    Returns
    ///    -------
    ///    Int
    ///        
    ///    
    pub fn len(&self) -> usize {
        self.embeddings.len()
    }

    ///    Returns the number of nodes in the embedding set.
    ///    
    ///    Returns
    ///    -------
    ///    Int - Can throw exception
    ///        
    ///    
    pub fn __len__(&self) -> PyResult<usize> {
        Ok(self.embeddings.len())
    }

    ///    Computes the distances between either a qualified node or embedding, using the current
    ///    distance method.  This is faster than extracting an embedding from the NodeEmbeddings
    ///    then issuing a distance call due to avoiding serialization (especially problematic for
    ///    big nodes).
    ///    
    ///    Parameters
    ///    ----------
    ///    e1 : Query
    ///        Fully Qualified Node or Embedding
    ///    
    ///    e2 : Query
    ///        Fully Qualified Node or Embedding
    ///    
    ///    Returns
    ///    -------
    ///    Float - Can throw exception
    ///        Throws an exception if a fully qualified node isn't present in the NodeEmbeddings
    ///    
    pub fn compute_distance(
        &self,
        e1: &Query,
        e2: &Query
    ) -> PyResult<f32> {
        Ok(self.inner.compute_distance(&e1.query, &e2.query)?)
    }

    ///    Returns the node and embedding at internal index `idx`.
    ///    
    ///    Parameters
    ///    ----------
    ///    idx : isize
    ///        Internal index.
    ///    
    ///    Returns
    ///    -------
    ///    (FQNode, List[Float]) - Can throw exception
    ///        
    ///    
    pub fn __getitem__(&self, idx: isize) -> PyResult<(FQNode, Vec<f32>)> {
        resolve_index(idx, self.inner.len())
            .and_then(|idx| self.inner.get(idx))
            .map(|(node, emb)| (node, emb.to_vec()))
            .ok_or_else(|| PyIndexError::new_err("Index out of range for embedding store!"))
    }

    ///    L2Norms the embeddings, useful for cosine similarity.
    ///    
    pub fn l2norm(&mut self) {
        self.inner.l2_normalize()
    }

    ///    Saves the NodeEmbeddings to disk
    ///    
    ///    Parameters
    ///    ----------
    ///    path : str
    ///        Path to store NodeEmbeddings.
    ///    
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    ///        
    ///    
    #[pyo3(signature = (path, comp_level=None))]
    pub fn save(&self, path: &str, comp_level: Option<u32>) -> PyResult<()> {
        Ok(self.inner.save(path, comp_level)?)
    }

    ///    Loads NodeEmbeddings from disk.
    ///    
    ///    Parameters
    ///    ----------
    ///    path : str
    ///        Path where NodeEmbeddings are stored.
    ///    
    ///    distance : Distance
    ///        Distance method to use for computing embedding similarity.
    ///    
    ///    filter_type : String or List[String] - Optional
    ///        If provided, only loads embeddings which match the provided node type.
    ///    
    ///        Default is None.
    ///
    ///    chunk_size : Int - Optional
    ///        If provided, changes the chunk size.  Larger chunk sizes lets Cloverleaf load
    ///        embeddings with greater parallelism at the expense of more memory.
    ///
    ///        Default is 1_000.
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    ///    
    #[staticmethod]
    #[pyo3(signature = (path, distance=None, filter_type=None, chunk_size=None, skip_rows=None))]
    pub fn load(
        py: Python<'_>,
        path: &str, 
        distance: Option<AnyDistance>, 
        filter_type: Option<&Bound<'_, PyAny>>, 
        chunk_size: Option<usize>,
        skip_rows: Option<usize>
    ) -> PyResult<Self> {
        let fts = convert_filter_type(filter_type)?;
        let distance = distance.map(|d| d.to_edist()).unwrap_or(CoreNodeEmbeddings::DEFAULT_DISTANCE);
        py.detach(move || {
            let inner = CoreNodeEmbeddings::load(path, distance, fts.as_ref(), chunk_size, skip_rows)?;
            Ok(NodeEmbeddings::from(inner))
        })
    }
}

/// Allows the user to build NodeEmbeddings incrementally.
#[pyclass]
struct NodeEmbeddingsBuilder {
    builder: CoreNodeEmbeddingsBuilder
}

#[pymethods]
impl NodeEmbeddingsBuilder {
    ///    Creates a NodeEmbeddingsBuilder.  Allows progressive addition of nodes and embeddings.
    ///    
    ///    Parameters
    ///    ----------
    ///    dist : Distance
    ///        Distance to construct the NodeEmbeddings.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    pub fn new(dist: AnyDistance) -> Self {
        NodeEmbeddingsBuilder { builder: CoreNodeEmbeddingsBuilder::new(dist.to_edist()) }
    }
    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("NodeEmbeddingsBuilder<Nodes={}, Distance={:?}>", self.builder.len(), self.builder.distance())
    }

    ///    Adds a fully qualified node and associated embedding to the buffer.
    ///    
    ///    Parameters
    ///    ----------
    ///    node : FQNode
    ///        Fully qualified Node
    ///    
    ///    embedding : List[Float]
    ///        Associated embedding
    ///    
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    ///        
    ///    
    pub fn add_embedding(
        &mut self, 
        node: FQNode, 
        embedding: Vec<f32>
    ) -> PyResult<()> {
        self.builder.add_embedding(&node.0, &node.1, &embedding).map_err(dimension_error)
    }

    ///    Creates the NodeEmbeddings.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings - Optional
    ///        If Embeddings have been added, creates the NodeEmbeddings.  Otherwise returns None.
    ///    
    pub fn build(&mut self) -> Option<NodeEmbeddings> {
        self.builder.build().map(NodeEmbeddings::from)
    }

}

/// Simple iterator over the vocab.
#[pyclass]
pub struct VocabIterator {
    vocab: Arc<Vocab>,
    cur_idx: usize
}

impl VocabIterator {
    fn new(vocab: Arc<Vocab>) -> Self {
        VocabIterator {
            vocab, cur_idx: 0
        }
    }
}

#[pymethods]
impl VocabIterator {

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<FQNode> {
        if slf.cur_idx < slf.vocab.len() {
            let (node_type, name) = slf.vocab.get_name(slf.cur_idx).unwrap();
            let fqn = ((*node_type).clone(), name.to_string());
            slf.cur_idx += 1;
            Some(fqn)
        } else {
            None
        }
    }
}

/// Which nodes NeighborhoodAligner aligns each node toward.
#[pyclass(from_py_object)]
#[derive(Clone)]
struct NeighborhoodSampler {
    sampler: AnyNeighbors
}

#[pymethods]
impl NeighborhoodSampler {
    ///    A node's direct neighbours, weighted by edge weight (the default).
    ///
    ///    Parameters
    ///    ----------
    ///    max_neighbors : Int - Optional
    ///        Keep only the first K edges (reweighted to sum to 1), for super nodes.  Default is
    ///        all.
    #[staticmethod]
    #[pyo3(signature = (max_neighbors=None))]
    pub fn edges(max_neighbors: Option<usize>) -> Self {
        NeighborhoodSampler { sampler: AnyNeighbors::Edges(EdgeNeighbors { max_neighbors }) }
    }

    ///    A node's personalised PageRank neighbourhood: random walks from it, following edges by
    ///    weight, score each node they end on by count / (walks * degree^beta); its top k other
    ///    nodes are weighted by score.  Computed per node while aligning.
    ///
    ///    Parameters
    ///    ----------
    ///    steps : Float
    ///        A whole number >= 1 is a fixed walk length (1: direct neighbours; 2 adds theirs);
    ///        a value in (0, 1) is the probability of stopping after each step.
    ///    k : Int - Optional
    ///        Nodes kept per neighbourhood.  Default is 30.
    ///    walks : Int - Optional
    ///        Walks per node.  Default is 1000.
    ///    beta : Float - Optional
    ///        Popularity discount; 0 is plain PPR.  Default is 0.
    ///    seed : Int - Optional
    #[staticmethod]
    #[pyo3(signature = (steps, k=None, walks=None, beta=None, seed=None))]
    pub fn ppr(steps: f32, k: Option<usize>, walks: Option<usize>, beta: Option<f32>, seed: Option<u64>) -> PyResult<Self> {
        Ok(NeighborhoodSampler { sampler: AnyNeighbors::Ppr(PprNeighbors::new(
            steps, k.unwrap_or(PprNeighbors::DEFAULT_K), walks.unwrap_or(PprNeighbors::DEFAULT_WALKS),
            beta.unwrap_or(PprNeighbors::DEFAULT_BETA), seed.unwrap_or(crate::DEFAULT_SEED))?) })
    }

    pub fn __repr__(&self) -> String {
        match &self.sampler {
            AnyNeighbors::Edges(e) => format!("NeighborhoodSampler.edges(max_neighbors={:?})", e.max_neighbors),
            AnyNeighbors::Ppr(p) => format!("NeighborhoodSampler.ppr(steps={:?}, k={}, walks={}, beta={})",
                                            p.steps(), p.k(), p.walks(), p.beta())
        }
    }
}

/// The listwise loss PprRankLearner trains with.
#[pyclass(from_py_object)]
#[derive(Clone)]
struct PprRankLoss {
    loss: PprLoss
}

#[pymethods]
impl PprRankLoss {
    ///    ListNet: cross entropy between each node's PPR list, as a distribution, and a softmax
    ///    over its dot products with the listed nodes and the negatives.
    ///
    ///    Parameters
    ///    ----------
    ///    passive : Bool - Optional
    ///        Skip positives already predicted at least as likely as their PPR weight.  Default
    ///        is True.
    #[staticmethod]
    #[pyo3(signature = (passive=None))]
    pub fn listnet(passive: Option<bool>) -> Self {
        PprRankLoss { loss: PprLoss::ListNet { passive: passive.unwrap_or(true), weight_decay: 0f32 } }
    }

    ///    Top-k ListMLE: the Plackett-Luce likelihood of the listed nodes coming first, in PPR
    ///    order, ahead of the negatives.
    #[staticmethod]
    pub fn listmle() -> Self {
        PprRankLoss { loss: PprLoss::ListMLE { weight_decay: 0f32 } }
    }

    ///    ApproxNDCG (Qin, Liu and Li, 2010): one minus NDCG over the list, with each node's rank
    ///    replaced by the smooth estimate 1 + sum_j sigmoid((s_j - s_i) / temperature).
    ///
    ///    Parameters
    ///    ----------
    ///    temperature : Float - Optional
    ///        Lower tracks the true rank more closely but has sharper gradients.  Default is 0.1.
    #[staticmethod]
    #[pyo3(signature = (temperature=None))]
    pub fn approxndcg(temperature: Option<f32>) -> PyResult<Self> {
        Ok(PprRankLoss { loss: PprLoss::approx_ndcg(
            temperature.unwrap_or(PprLoss::DEFAULT_APPROX_NDCG_TEMPERATURE), 0f32)? })
    }

    ///    LambdaRank (Burges et al., 2006), as the loss of Wang et al. (2018): a logistic loss,
    ///    ln(1 + exp((s_j - s_i) / temperature)), on every pair of a listed node and a node of
    ///    lower gain, weighted by how much swapping the two at their current ranks would change
    ///    NDCG.
    ///
    ///    Parameters
    ///    ----------
    ///    temperature : Float - Optional
    ///        Lower makes the pairwise loss sharper.  Default is 1.
    #[staticmethod]
    #[pyo3(signature = (temperature=None))]
    pub fn lambdarank(temperature: Option<f32>) -> PyResult<Self> {
        Ok(PprRankLoss { loss: PprLoss::lambda_rank(
            temperature.unwrap_or(PprLoss::DEFAULT_LAMBDA_RANK_TEMPERATURE), 0f32)? })
    }

    pub fn __repr__(&self) -> String {
        match self.loss {
            PprLoss::ListNet { passive, .. } => format!("PprRankLoss.listnet(passive={})", if passive { "True" } else { "False" }),
            PprLoss::ListMLE { .. } => "PprRankLoss.listmle()".to_string(),
            PprLoss::ApproxNdcg { temperature, .. } => format!("PprRankLoss.approxndcg(temperature={})", temperature),
            PprLoss::LambdaRank { temperature, .. } => format!("PprRankLoss.lambdarank(temperature={})", temperature)
        }
    }
}

/// Wraps the NeighborhoodAligner algorithm.
#[pyclass]
struct NeighborhoodAligner {
    aligner: NA<AnyNeighbors>
}

#[pymethods]
impl NeighborhoodAligner {
    ///    Creates a new NeighborhoodAligner.  NeighborhoodAligner adjusts provided NodeEmbeddings
    ///    to capture graph structure, which can be useful for capturing popularity and reinforces
    ///    community.
    ///    
    ///    Parameters
    ///    ----------
    ///    alpha : Float - Optional
    ///        If provided, alpha ~ [0,1] adjust how much influence to place on graph structure
    ///        versus the original embedding.  Higher values of alpha result in more preference
    ///        toward the original embedding, whereas lower values bias more toward graph structure
    ///    
    ///    max_neighbors : Int - Optional
    ///        Number of neighbors to consider for alignment: the same as
    ///        sampler=NeighborhoodSampler.edges(max_neighbors).
    ///
    ///        Default is All.
    ///
    ///    sampler : NeighborhoodSampler - Optional
    ///        Which nodes each node is aligned toward, e.g. NeighborhoodSampler.ppr(2) for walks
    ///        of two steps.  Default is its direct neighbours.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (alpha=None, max_neighbors=None, sampler=None))]
    pub fn new(alpha: Option<f32>, max_neighbors: Option<usize>, sampler: Option<NeighborhoodSampler>) -> PyResult<Self> {
        let sampler = match (sampler, max_neighbors) {
            (Some(_), Some(_)) => return Err(PyValueError::new_err(
                "pass max_neighbors or sampler, not both (NeighborhoodSampler.edges takes max_neighbors)")),
            (Some(s), None) => s.sampler,
            (None, m) => AnyNeighbors::Edges(EdgeNeighbors { max_neighbors: m })
        };
        Ok(NeighborhoodAligner { aligner: NA::with_sampler(alpha, sampler) })
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("NeighborhoodAligner<Alpha={:?}, Sampler={}>", self.aligner.alpha,
                NeighborhoodSampler { sampler: self.aligner.sampler }.__repr__())
    }

    ///    Creates a new NodeEmbeddings which is the result of neighborhood alignment.
    ///    
    ///    Parameters
    ///    ----------
    ///    embeddings : NodeEmbeddings
    ///        Original NodeEmbeddings
    ///    
    ///    graph : Graph
    ///        Graph structure to use for influencing a Node Embedding.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        
    ///    
    pub fn align(&self, 
        embeddings: &NodeEmbeddings, 
        graph: &Graph
    ) -> PyResult<NodeEmbeddings> {
        Ok(NodeEmbeddings::from(self.aligner.align_all(&embeddings.inner, &graph.inner)?))
    }

    ///    Instead of aligning embeddings in memory, instead progressively writes them out.  This
    ///    is key for managing extremely large graphs with large numbers of nodes, where memory is
    ///    dominated by the afforementioned items.
    ///    
    ///    Parameters
    ///    ----------
    ///    path : str
    ///        Path to align nodes to
    ///    
    ///    embeddings : NodeEmbeddings
    ///        Original NodeEmbeddings
    ///    
    ///    graph : Graph
    ///        Graph to use for neighborhood structure
    ///    
    ///    chunk_size : Int - Optional
    ///        Chunk size to do in parallel.  Higher numbers spend more time in multithreaded
    ///        computation at the expense of memory.
    ///
    ///        Default is 10_000
    ///    
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    ///        
    ///    
    #[pyo3(signature = (path, embeddings, graph, chunk_size=None, comp_level=None))]
    pub fn align_to_disk(
        &self, 
        path: &str,
        embeddings: &NodeEmbeddings, 
        graph: &Graph,
        chunk_size: Option<usize>,
        comp_level: Option<u32>
    ) -> PyResult<()> {
        Ok(self.aligner.align_to_disk(path, &embeddings.inner, &graph.inner,
                                      chunk_size.unwrap_or(NA::<AnyNeighbors>::DEFAULT_CHUNK_SIZE), comp_level)?)
    }


}

/// Aligns an adhoc embedding to a transform embedding state, typically from Neighborhood
/// transforms
#[pyclass]
struct EmbeddingAligner {
    aligner: CoreEmbeddingAligner
}

#[pymethods]
impl EmbeddingAligner {
    ///    Creates a new EmbeddingAligner.
    ///
    ///    This allows for adjusting an adhoc embedding which doesn't exist in the original graph.
    ///    It does this by first constructing a set of nearest nodes via the original node
    ///    embeddings, computing their relative distances, and then attempting to preserve them in
    ///    the transformed space.
    ///
    ///    The idea is that nodes that were close in the original space should still roughly be
    ///    close in the transformed space.
    ///
    ///    It uses approximate nearest neighbors to make it tractable.
    ///    
    ///    Parameters
    ///    ----------
    ///    num_nodes : Int
    ///        Closest K nodes to consider to learn mapping.
    ///    
    ///    random_nodes : Int - Optional
    ///        If provided, also samples random nodes as anchors.
    ///
    ///        Default is 0.
    ///    
    ///    alpha, error, max_iters : Optional
    ///        The "distances" method's learning rate, relative error change to stop at, and
    ///        maximum steps.  Defaults 0.1, 0.01 and 10.
    ///    
    ///    method : Str - Optional
    ///        How the anchors place the embedding.  "distances" (default) optimises it so its
    ///        distances to the anchors after alignment match those before.  "mean_shift" moves
    ///        it by the anchors' mean displacement, emb + mean(translated - original): it moves
    ///        as its nearest neighbours did, no optimisation involved.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (num_nodes, random_nodes=None, alpha=None, error=None, max_iters=None, method=None))]
    pub fn new(
        num_nodes: usize, 
        random_nodes: Option<usize>,
        alpha: Option<f32>,
        error: Option<f32>,
        max_iters: Option<usize>,
        method: Option<String>
    ) -> PyResult<Self> {
        let d = CoreEmbeddingAligner::new(num_nodes);
        let method = AlignMethod::parse(method.as_deref().unwrap_or("distances"), alpha, error, max_iters)?;
        Ok(EmbeddingAligner { aligner: CoreEmbeddingAligner {
            num_nodes,
            random_nodes: random_nodes.unwrap_or(d.random_nodes),
            method
        } })
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("EmbeddingAligner<NumNodes={}, RandomNodes={}, Method={}>",
                self.aligner.num_nodes, self.aligner.random_nodes, self.aligner.method.name())
    }

    ///    Transforms an embedding to the post neighborhood aligned space.
    ///    
    ///    Parameters
    ///    ----------
    ///    orig_embeddings : NodeEmbeddings
    ///        Embeddings before alignment, in the query's space.  The anchors are searched for here.
    ///    
    ///    orig_ann : EmbAnn
    ///        Approximate Nearest Neighbor index over orig_embeddings.
    ///    
    ///    translated_embeddings : NodeEmbeddings
    ///        The same nodes' embeddings after alignment: the space to map into.
    ///    
    ///    emb : Query
    ///        An embedding in orig_embeddings' space, or a node looked up in orig_embeddings.
    ///    
    ///    seed : Int - Optional
    ///        If provided, uses the random seed.  Default is global seed
    ///    
    ///    Returns
    ///    -------
    ///    List[Float] - Can throw exception
    ///        Returns the new embedding
    ///
    #[pyo3(signature = (orig_embeddings, orig_ann, translated_embeddings, emb, seed=None))]
    pub fn align(&self, 
        orig_embeddings: &NodeEmbeddings, 
        orig_ann: &EmbAnn,
        translated_embeddings: &NodeEmbeddings,
        emb: &Query,
        seed: Option<u64>
    ) -> PyResult<Vec<f32>> {
        Ok(self.aligner.align_query(&orig_embeddings.inner, &orig_ann.ann, &translated_embeddings.inner,
                                    &emb.query, seed.unwrap_or(ALIGN_SEED))?)
    }

    ///    Transforms a set of embeddings to the post neighborhood aligned space.
    ///    
    ///    Parameters
    ///    ----------
    ///    orig_embeddings : NodeEmbeddings
    ///        Embeddings before alignment, in the query's space.  The anchors are searched for here.
    ///    
    ///    orig_ann : EmbAnn
    ///        Approximate Nearest Neighbor index over orig_embeddings.
    ///    
    ///    translated_embeddings : NodeEmbeddings
    ///        The same nodes' embeddings after alignment: the space to map into.
    ///    
    ///    queries : List[Query]
    ///        Embeddings in orig_embeddings' space, or nodes looked up in orig_embeddings.
    ///    
    ///    seed : Int - Optional
    ///        If provided, uses the random seed.  Default is global seed
    ///    
    ///    Returns
    ///    -------
    ///    List[List[Float]] - Can throw exception
    ///        
    ///    
    #[pyo3(signature = (orig_embeddings, orig_ann, translated_embeddings, queries, seed=None))]
    pub fn bulk_align(&self, 
        orig_embeddings: &NodeEmbeddings, 
        orig_ann: &EmbAnn,
        translated_embeddings: &NodeEmbeddings,
        queries: Vec<Query>,
        seed: Option<u64>
    ) -> PyResult<Vec<Vec<f32>>> {
        let queries: Vec<_> = queries.into_iter().map(|q| q.query).collect();
        Ok(self.aligner.bulk_align(&orig_embeddings.inner, &orig_ann.ann, &translated_embeddings.inner,
                                   &queries, seed.unwrap_or(ALIGN_SEED))?)
    }


}

/// Wrapper for the relatively crappy ANN solution.
#[pyclass]
struct GraphAnn {
    ann: CoreGraphAnn
}

#[pymethods]
impl GraphAnn {
    ///    Creates a Graph Approximate Nearest Neighbor instance.  GraphANN uses random walks and
    ///    A* to climb areas in the graph that are likely to lead to neighbors relatively close to
    ///    the desired provided embedding.
    ///
    ///    It's ok.  It highly depends on the quality of the Graph and how likely nodes of
    ///    interest are homopholous.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to explore
    ///    
    ///    max_steps : Int - Optional
    ///        Maximum number of steps in graph space to explore.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (graph, max_steps=None))]
    pub fn new(graph: &Graph, max_steps: Option<usize>) -> Self {
        let max_steps = max_steps.unwrap_or(CoreGraphAnn::DEFAULT_MAX_STEPS);
        GraphAnn { ann: CoreGraphAnn::new(&graph.inner, max_steps) }
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("GraphANN<MaxSteps={}>", self.ann.max_steps())
    }

    ///    Attempts to find approximate nearest neighbors in graph space
    ///    
    ///    Parameters
    ///    ----------
    ///    query : Query
    ///        Embedding to look for. 
    ///    
    ///    embeddings : NodeEmbeddings
    ///        Set of embeddings defining a distance metric which is used for A*.
    ///    
    ///    k : Int
    ///        Top K items to return from the walk.
    ///    
    ///    seed : Int - Optional
    ///        If provided, uses the provided seed.  Otherwise uses the global seed.
    ///    
    ///    Returns
    ///    -------
    ///    List[(FQNode, f32)] - Can throw exception
    ///        Set of fully qualified nodes and associated scores.
    ///    
    #[pyo3(signature = (query, embeddings, k, seed=None))]
    pub fn find(
        &self, 
        query: &Query,
        embeddings: &NodeEmbeddings, 
        k: usize, 
        seed: Option<u64>
    ) -> PyResult<Vec<(FQNode, f32)>> {
        let nodes = self.ann.find(&query.query, &embeddings.inner, k, seed.unwrap_or(GRAPH_ANN_SEED))?;
        Ok(self.ann.graph().vocab().name_distances(nodes))
    }
}

/// Wrapper for a much better ANN solution for embeddings
#[pyclass]
struct EmbAnn {
    ann: Ann
}

#[pymethods]
impl EmbAnn {

    ///    Creates an ANN on a set of node embeddings.  This uses the random projection trees to
    ///    construct a relatively fast ANN lookup.
    ///    
    ///    Parameters
    ///    ----------
    ///    embs : NodeEmbeddings
    ///        Node embedding set for building the ANN 
    ///    
    ///    n_trees : Int
    ///        Number of trees to build.  The more trees, the better the accuracy at the expense of
    ///        memory and compute.
    ///    
    ///    max_nodes_per_leaf : Int
    ///        Determines whether a node should split.  Lower max nodes per leaf creates deeper,
    ///        more accurate trees, at the expense of more memory.
    ///
    ///    test_hp_per_split : Int - Optional
    ///        Number of candidate hyperplanes to pick before selecting a splitting hyperplane.
    ///        More usually results in cleaner splits at the expense of compute.
    ///    
    ///    num_sampled_nodes_split_test : Int - Optional
    ///        When determining the pseudo clusters for splitting during random projections, the
    ///        number of nodes to use to "estimate" each cluster.  More means more accurate pseudo
    ///        clusters at the cost of more compute.
    ///
    ///    seed : Int - Optional
    ///        If provided, uses this seed for randomization.  Otherwise uses the global seed.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (embs, n_trees, max_nodes_per_leaf, test_hp_per_split=None, num_sampled_nodes_split_test=None, filter_type=None, seed=None))]
    pub fn new(
        embs: &NodeEmbeddings, 
        n_trees: usize,
        max_nodes_per_leaf: usize,
        test_hp_per_split: Option<usize>,
        num_sampled_nodes_split_test: Option<usize>,
        filter_type: Option<&Bound<'_, PyAny>>,
        seed: Option<u64>
    ) -> PyResult<Self> {
        // If filter_type is provided, only build an index to reference those nodes.
        let fts = convert_filter_type(filter_type)?;
        let mut ann = Ann::new();
        ann.fit_named(&embs.inner, n_trees, max_nodes_per_leaf, test_hp_per_split,
                      num_sampled_nodes_split_test, fts.as_ref(), seed.unwrap_or(ANN_SEED));
        Ok(EmbAnn { ann: ann })

    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("EmbANN<N_Trees={}>", self.ann.num_trees())
    }

    ///    Find the nearest neighbors of a provided embedding using the EmbANN index.
    ///    
    ///    Parameters
    ///    ----------
    ///    embeddings : NodeEmbeddings
    ///        Embeddings used in constructing the trees.
    ///    
    ///    query : Query
    ///        Query of item to look for
    ///    
    ///    Returns
    ///    -------
    ///    List[(FQNode, f32)] - Can throw exception
    ///        List of fully qualified nodes and their associated distances.
    ///    
    #[pyo3(signature = (embeddings, query, k, min_search_size=None))]
    pub fn find(
        &self, 
        embeddings: &NodeEmbeddings,
        query: &Query,
        k: usize,
        min_search_size: Option<usize>
    ) -> PyResult<Vec<(FQNode, f32)>> {
        let query_embedding = embeddings.inner.resolve(&query.query)?;
        let nodes = self.ann.predict(&embeddings.embeddings, query_embedding, k, min_search_size);
        Ok(embeddings.vocab.name_distances(nodes))
    }

    pub fn find_leaf_indices(
        &self, 
        query: Vec<f32>
    ) -> PyResult<Vec<usize>> {
        let nodes = self.ann.predict_leaf_indices(&query);
        Ok(nodes)
    }

    pub fn find_leaf_paths(
        &self, 
        query: Vec<f32>
    ) -> PyResult<Vec<Vec<usize>>> {
        let nodes = self.ann.predict_leaf_paths(&query);
        Ok(nodes)
    }

    pub fn depth(&self) -> Vec<usize> {
        self.ann.depth()
    }
}


///
/// Wrapper for the Supervised Monte-Carlo Iteration.  It stores the reward maps on the struct.
#[pyclass]
struct Smci {
    graph: NamedGraph,
    /// Maps Node 1 -> Node 2 = Reward
    rewards: PairRewards
}

/// Builds a table indexed by graph node id which yields the matching embedding id, if any.

#[pymethods]
impl Smci {
    #[new]
    pub fn new(graph: &Graph) -> Self {
        Smci {
            graph: graph.inner.clone(),
            rewards: PairRewards::new(&graph.inner)
        }
    }

    pub fn add_reward(
        &mut self, 
        from_node: FQNode, 
        to_node: FQNode, 
        reward: f32
    ) -> PyResult<()> {
        Ok(self.rewards.add((&from_node.0, &from_node.1), (&to_node.0, &to_node.1), reward)?)
    }

    #[pyo3(signature = (iterations, num_walks, alpha, discount, step_penalty, explore_pct, restart_prob, compression=None, embeddings=None, seed=None))]
    pub fn optimize(
        &self, 
        iterations: usize,
        num_walks: usize,
        alpha: f32,
        discount: f32,
        step_penalty: f32,
        explore_pct: f32,
        restart_prob: f32,
        compression: Option<f32>,
        embeddings: Option<&NodeEmbeddings>,
        seed: Option<u64>
    ) -> PyResult<Graph> {
        let d = SupervisedMCIteration::new(
            iterations, num_walks, alpha, discount, step_penalty, explore_pct, restart_prob);
        let smci = SupervisedMCIteration {
            compression: compression.unwrap_or(d.compression),
            seed: seed.unwrap_or(d.seed),
            ..d
        };
        let new_graph = smci.learn_rewards(&self.graph, &self.rewards, embeddings.map(|e| &e.inner))?;
        Ok(Graph::from(new_graph))

    }
}

/// Implements Bellman expectation equation for graph-based policy evaluation.
/// Treats the graph as an MDP where nodes are states and outgoing edges are actions.
/// Computes the optimal value function V(s) given a per-node reward signal, then reweights
/// edges via softmax to bias trajectories toward higher-value states.
#[pyclass]
struct PolicyEvaluation {
    pe: PEA,
    rewards: NodeRewards
}

#[pymethods]
impl PolicyEvaluation {
    ///    Creates a PolicyEvaluation instance seeded from a graph's vocabulary.
    ///
    ///    The graph itself is NOT stored on the returned object.  Pass it back
    ///    to `optimize(graph)` when you're ready to run.  This avoids holding
    ///    an extra reference to the graph, which would force a full copy of
    ///    its edges inside `optimize`.
    ///
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph whose vocabulary and size seed this PolicyEvaluation.  The
    ///        same graph should be passed to `optimize` later.
    ///
    ///    gamma : Float - Optional
    ///        Discount factor ~ [0, 1).  Higher values make the agent plan further
    ///        ahead.  Default is 0.99.
    ///
    ///    iterations : Int - Optional
    ///        Maximum number of Bellman update sweeps.  Default is 100.
    ///
    ///    eps : Float - Optional
    ///        Convergence threshold.  Stops early when L2 change in V is below eps.
    ///        Default is 1e-6.
    ///
    ///    temperature : Float - Optional
    ///        Controls the sharpness of the softmax policy extraction.  Lower values
    ///        produce a near-deterministic policy; higher values keep edges uniform.
    ///        Default is 1.0.
    ///
    ///    Returns
    ///    -------
    ///    Self
    #[new]
    #[pyo3(signature = (graph, gamma=None, iterations=None, eps=None, temperature=None))]
    pub fn new(
        graph: &Graph,
        gamma: Option<f32>,
        iterations: Option<usize>,
        eps: Option<f32>,
        temperature: Option<f32>,
    ) -> Self {
        let d = PEA::default();
        let pe = PEA {
            gamma: gamma.unwrap_or(d.gamma),
            iterations: iterations.unwrap_or(d.iterations),
            eps: eps.unwrap_or(d.eps),
            temperature: temperature.unwrap_or(d.temperature),
            ..d
        };
        PolicyEvaluation { pe, rewards: NodeRewards::new(&graph.inner) }
    }

    pub fn __repr__(&self) -> String {
        format!(
            "PolicyEvaluation<gamma={}, iterations={}, eps={}, temperature={}>",
            self.pe.gamma, self.pe.iterations, self.pe.eps, self.pe.temperature
        )
    }

    ///    Sets the reward for a specific node.
    ///
    ///    Parameters
    ///    ----------
    ///    node : FQNode
    ///        Fully qualified node: (NodeType, NodeName)
    ///
    ///    reward : Float
    ///        Reward value for the node.
    ///
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    pub fn set_reward(&mut self, node: FQNode, reward: f32) -> PyResult<()> {
        Ok(self.rewards.set(&node.0, &node.1, reward)?)
    }

    ///    Loads rewards from a tab-separated file.  Format per line:
    ///    node_type<TAB>node_name<TAB>reward
    ///
    ///    Nodes not present in the file retain their current reward (default 0).
    ///
    ///    Parameters
    ///    ----------
    ///    path : String
    ///        Path to the rewards file.
    ///
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    pub fn load_rewards(&mut self, path: &str) -> PyResult<()> {
        Ok(self.rewards.load(path)?)
    }

    ///    Runs policy evaluation and rewrites the passed graph's edge weights
    ///    in place.
    ///
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to optimize.  Must have been built from the same vocabulary
    ///        as this PolicyEvaluation.  Edge weights are mutated in place;
    ///        no new Graph is returned.
    ///
    ///    no_copy : Bool - Optional
    ///        When True (default), raises an exception instead of silently
    ///        copying the graph if it has other live references.  This is the
    ///        whole point of the refactor — accidental allocations should be
    ///        loud.  Pass False to opt into a full copy when that's what you
    ///        want.
    ///
    ///    indicator : Bool - Optional
    ///        Show a progress bar while iterating.  Defaults to True.
    ///
    ///    Returns
    ///    -------
    ///    () - Can throw exception
    #[pyo3(signature = (graph, no_copy=None, indicator=None))]
    pub fn optimize(
        &self,
        graph: &mut Graph,
        no_copy: Option<bool>,
        indicator: Option<bool>,
    ) -> PyResult<()> {
        let pe = PEA { indicator: indicator.unwrap_or(self.pe.indicator), ..self.pe };
        pe.optimize_rewards(&mut graph.inner, &self.rewards, !no_copy.unwrap_or(true)).map_err(|e| match e {
            Error::VocabMismatch(_) => PyValueError::new_err(
                "PolicyEvaluation was built from a different graph's vocabulary; \
                 construct a new PolicyEvaluation from this graph before optimizing."),
            Error::WouldCopyGraph => PyRuntimeError::new_err(
                "Cannot optimize in place: this graph has other live \
                 references, so running the optimizer would require \
                 making a full copy of it.  Release the other references \
                 (for example, drop any other Python variables pointing \
                 at the same graph) or pass no_copy=False to allow the \
                 copy."),
            e => e.into()
        })
    }
}


/// 
#[pyclass]
#[derive(Clone,Debug)]
struct PprRankLearner {
    /// The learner; each learn_features call sets its indicator and seed.
    ppr_rank: PprRank
}

#[pymethods]
impl PprRankLearner {

    ///    Createsa a PPR Rank Learner.  PPR Rank Learner optimizes similarities based on a nodes
    ///    local neighborhood:
    ///
    ///    1. For each node, compute their top K local neighborhood based on sampling, including
    ///       relative weight.
    ///    2. During optimization, sample N negatives
    ///    3. Optimize a listwise lost which pushes the local neighborhood higher than the randomly
    ///       sampled negatives.
    ///
    ///    This has some interesting dynamics.  Unlike EmbeddingPropagation, this captures
    ///    neighborhoods and local clusters instead of just immediate neighbors; this allows the
    ///    algorithm to better bias toward local topologies rather than basic connections.
    ///    It also is able to use ranking listwise metrics for optimization since the PPR estimate
    ///    gives an ordering to nodes.
    ///    
    ///    Parameters
    ///    ----------
    ///    alpha : Float
    ///        Learning Rate
    ///    
    ///    batch_size : Int
    ///        Batch size
    ///    
    ///    dims : Int
    ///        Dimension of the feature and eventual node embeddings.
    ///    
    ///    passes : Int
    ///        Number of passes to use
    ///    
    ///    steps : Float
    ///        Restart probability.  When steps ~ [0,1), it results in a restart probability.  When
    ///        steps ~ [1,inf], it is treated as a fixed length walk.
    ///    
    ///    walks : Int
    ///        Number of samples to collect.
    ///    
    ///    k : Int
    ///        Top K nearest neighbors according to PPR estimates.
    ///    
    ///    negatives : Int
    ///        Number of random negatives to use.
    ///    
    ///    loss : PprRankLoss - Optional
    ///        PprRankLoss.listnet() (default), .listmle(), .approxndcg() or .lambdarank().
    ///    
    ///    compression : Float - Optional
    ///        This will either accentuate or depress the PPR scores for the local neighborhood.
    ///        Higher compressions will accentuate, lower compressions will depress.
    ///    
    ///    beta : Float - Optional
    ///        Determines how much to bias toward community structure versus rarer nodes.
    ///
    ///        Default is 0.8
    ///    
    ///    num_features : f32- Optional
    ///        How many features to use to construct nodes.  If provided, will randomly sample
    ///        features each construction.
    ///
    ///        Default is all
    ///    
    ///    weight_decay : Float - Optional
    ///        If provided, applies weight decar to feature embeddings.
    ///
    ///        Default is 0.
    ///    
    ///    valid_pct : Float - Optional
    ///        If provided, uses a subset of the graph for validation.
    ///    
    ///    optimizer : Optimizer - Optional
    ///        Optimizer for the feature embeddings, e.g. Optimizer.adamw(0.01).  Unrelated to
    ///        `weight_decay` above, which adds a penalty term to the loss.
    ///
    ///        Default is Optimizer.adam().
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    ///    
    #[new]
    #[pyo3(signature = (alpha, batch_size, dims, passes, steps, walks, k, negatives, loss=None, compression=None, beta=None, num_features=None, weight_decay=None, valid_pct=None, optimizer=None))]
    fn new(
         // Learning rate
        alpha: f32, 
 
        // Batch size 
        batch_size: usize, 

        // Node embedding size
        dims: usize,

        // Number of passes to run
        passes: usize,

        // Number of steps to take
        steps: f32,

        // Number of walks per node
        walks: usize,

        // Number of neighbors to extract from random walk
        k: usize,

        // Number of  negatives, produced from random walks.  The quality of these deeply
        // depend on the quality of the graph
        negatives: usize,

        // Loss to use
        loss: Option<PprRankLoss>,

        // The PPR scores are either accentuated or depressed by the compression factor
        compression: Option<f32>,
        
        // How much to benefit rarer/popular items
        beta: Option<f32>,

        num_features: Option<f32>,

        weight_decay: Option<f32>, 

        // Percentage of nodes to use for validation
        valid_pct: Option<f32>,

        // Optimizer for the feature embeddings
        optimizer: Option<OptimizerSpec>,

    ) -> PyResult<Self> {

        let steps = Sample::steps(steps)
            .map_err(|_| PyValueError::new_err("Steps must be between [0, inf)"))?;
        let num_features = num_features
            .map(|mf| Sample::new(mf))
            .unwrap_or(Ok(Sample::All))
            .map_err(|_err| PyValueError::new_err("num features must be either None, or (0, N)"))?;
        let d = PprRank::new(alpha, batch_size, dims, passes, steps, walks, k, negatives);
        let loss = loss.map(|l| l.loss).unwrap_or(d.loss).with_weight_decay(weight_decay.unwrap_or(0f32));
        Ok(PprRankLearner { ppr_rank: PprRank {
            loss,
            num_features,
            compression: compression.unwrap_or(d.compression),
            valid_pct: valid_pct.unwrap_or(d.valid_pct),
            beta: beta.unwrap_or(d.beta),
            optimizer: optimizer.map(|o| o.kind).unwrap_or(d.optimizer),
            ..d
        } })
    }
    
    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("{:?}", self)
    }

    ///    Learns the feature embeddings for a given graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to use for construction.
    ///    
    ///    features : FeatureSet
    ///        FeatureSet mapping nodes -> features
    ///    
    ///    feature_embeddings : mut NodeEmbeddings - Optional
    ///        If provided, uses the feature_embeddings passed in as a starting point.  Otherwise,
    ///        creates a new randomly initialized NodeEmbedding.
    ///
    ///        Default is new.
    ///    
    ///    indicator : Bool - Optional
    ///        If provided, shows an indicator.
    ///
    ///        Default is True
    ///    
    ///    seed : Int - Optional
    ///        If provided, uses the seed for all stochastic processes.
    ///
    ///        Default is a fixed global seed.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        Learned Feature Embeddings.
    ///    
    #[pyo3(signature = (graph, features, feature_embeddings=None, indicator=None, seed=None))]
    pub fn learn_features(
        &self, 
        graph: &Graph, 
        features: &mut FeatureSet,
        feature_embeddings: Option<&mut NodeEmbeddings>,
        indicator: Option<bool>,
        seed: Option<u64>
    ) -> PyResult<NodeEmbeddings> {

        let ppr_rank = PprRank {
            indicator: indicator.unwrap_or(true),
            seed: seed.unwrap_or(SEED),
            ..self.ppr_rank.clone()
        };

        let warm_start = take_warm_start(&graph.inner, &mut features.inner, feature_embeddings)?;
        Ok(NodeEmbeddings::from(ppr_rank.learn_features(&graph.inner, &mut features.inner, warm_start)?))
    }

}

#[pyclass]
/// Method holding sparse embeddings
struct VpcgFeatureMappings {
    inner: CoreVpcgFeatureMappings
}

#[pymethods]
impl VpcgFeatureMappings {
    ///    Retrieves the feature mappings and weights for a given node.
    ///    
    ///    Parameters
    ///    ----------
    ///    node : FQNode
    ///        Node to retrieve sparse embeddings from.
    ///    
    pub fn get_feature_map(
        &self, 
        node: FQNode
    ) -> PyResult<Vec<(usize, f32)>> {
        Ok(self.inner.get(&node.0, &node.1)?.to_vec())
    }

    ///    Retrieves the feature mappings and weights for a given NodeID.
    pub fn __getitem__(
        &self, 
        node_id: NodeID 
    ) -> PyResult<Vec<(usize, f32)>> {
        Ok(self.inner.get_by_id(node_id)?.to_vec())
    }

}

/// Tells the VPCG algorithm how to weight the initial features
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone,PartialEq)]
pub enum FeatureWeight {
    /// All features are initialized uniformly: 1 / feat
    Uniform,

    /// All features are initialized as 1 / feat_count.ln()
    IDF
}

impl From<FeatureWeight> for VFeatureWeight {
    fn from(w: FeatureWeight) -> Self {
        match w {
            FeatureWeight::Uniform => VFeatureWeight::Uniform,
            FeatureWeight::IDF => VFeatureWeight::IDF
        }
    }
}

/// Learns VPCG vectors on a graph.
#[pyclass]
struct VpcgEmbedder {
    vpcg: VPCG,
    dims: usize
}

#[pymethods]
impl VpcgEmbedder {
    ///    Creates a VPCGEmbedder.  VPCG uses bipartite graphs with features to learn embeddings
    ///    that attempt to bridge the semantic gap.  It is highly effective on Search and
    ///    Recommendation problems.
    ///
    ///    The graph needs to be a bipartite graph where one side of the graph has a distinct type
    ///    from the other side.
    ///    
    ///    Parameters
    ///    ----------
    ///    max_terms : Int
    ///        Max terms to store on each node during propagation.
    ///    
    ///    passes : Int
    ///        Number of passes to perform.  A good starting point is 10
    ///    
    ///    dims : Int
    ///        Number of dimensions for the final NodeEmbeddings.
    ///    
    ///    alpha : Float - Optional
    ///        If provided, alpha ~ [0,1] allows nodes to reinforce their own features over the propagated
    ///        features.  Higher alphas rely more on propagated features whereas lower alphas
    ///        attempt to preserve the original feature set more.
    ///
    ///        Default is 1.
    ///    
    ///    err : Float - Optional
    ///        Suppresses terms with a weight of less than err.  Default is 1e-5
    ///
    ///    feature_weight : FeatureWeight - Optional
    ///        Whether to weight each feature uniformly or based on the IDF
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (max_terms, passes, dims, alpha=None, err=None, feature_weight=None))]
    pub fn new(
        max_terms: usize, 
        passes: usize, 
        dims: usize, 
        alpha: Option<f32>, 
        err: Option<f32>,
        feature_weight: Option<FeatureWeight>
    ) -> Self {
        let d = VPCG::new(max_terms, passes);
        let vpcg = VPCG {
            alpha: alpha.unwrap_or(d.alpha),
            err: err.unwrap_or(d.err),
            feature_weight: feature_weight.map(VFeatureWeight::from).unwrap_or(d.feature_weight),
            ..d
        };
        VpcgEmbedder { vpcg, dims }
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("VPCGEmbedder<MaxTerms={}, Passes={}, Dims={}, Alpha={}, Err={}>",
                self.vpcg.max_terms, self.vpcg.iterations, self.dims, self.vpcg.alpha, self.vpcg.err)
    }

    ///    Learns VPCG embeddings on the graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to use for bipartite structure
    ///    
    ///    features : FeatureSet
    ///        Features to propagate between nodes
    ///    
    ///    start_node_type : String or List[String]
    ///        Starting node type(s) for propagation.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        New NodeEmbeddings capturing the VPCG Embeddings.
    ///    
    pub fn learn(&self, 
        graph: &Graph, 
        features: &mut FeatureSet,
        start_node_type: &Bound<'_, PyAny>
    ) -> PyResult<NodeEmbeddings> {
        let mappings = self.learn_feature_mapping(graph, features, start_node_type)?;
        Ok(NodeEmbeddings::from(mappings.inner.into_embeddings(self.dims)?))
    }

    ///    Learns VPCG feature maps on the graph.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to use for bipartite structure
    ///    
    ///    features : FeatureSet
    ///        Features to propagate between nodes
    ///    
    ///    start_node_type : String or List[String]
    ///        Starting node type(s) for propagation.
    ///    
    ///    Returns
    ///    -------
    ///    VpcgFeatureMappings
    ///        New FeatureMaps.
    ///    
    pub fn learn_feature_mapping(&self, 
        graph: &Graph, 
        features: &mut FeatureSet,
        start_node_type: &Bound<'_, PyAny>
    ) -> PyResult<VpcgFeatureMappings> {
        let start_node_types = single_or_multistring(start_node_type)?;
        let inner = self.vpcg.learn_named(&graph.inner, &mut features.inner, &start_node_types)?;
        Ok(VpcgFeatureMappings { inner })

    }

}

/// Embeds nodes with FastRP: very sparse random projections, smoothed over the graph.
#[pyclass]
struct FastRPEmbedder {
    inner: FastRP
}

#[pymethods]
impl FastRPEmbedder {
    ///    Creates a FastRPEmbedder.  FastRP (Chen et al., 2019) trains nothing: every node starts
    ///    from a very sparse random vector, and its embedding is a weighted sum of that vector's
    ///    propagations through the graph, each scaled to unit length:
    ///
    ///        E = sum_i weights[i] * N_i / |N_i|,  N_0 = degree^normalization_strength * R,
    ///        N_i = P N_{i-1}  (P averages over a node's neighbours, by edge weight)
    ///
    ///    Given a FeatureSet, part of each starting vector comes from the node's features
    ///    instead, so nodes sharing features start close.  Random vectors are hashed from node and
    ///    feature names, so a seed gives the same embeddings whatever the node order.  Memory is
    ///    up to three floats per node per dimension.
    ///
    ///    Parameters
    ///    ----------
    ///    dims : Int
    ///        Number of dimensions of the embeddings.
    ///
    ///    weights : List[Float] - Optional
    ///        weights[0] weighs a node's own starting vector and weights[i] its propagation i hops
    ///        out, so there are len(weights) - 1 propagations.  Default [0, 0, 1, 1].
    ///
    ///    normalization_strength : Float - Optional
    ///        Scales each starting vector by its node's degree to this power: negative values
    ///        quiet high-degree nodes in their neighbours' embeddings.  Default 0.
    ///
    ///    sparsity : Float - Optional
    ///        Each random entry is +1 or -1 with probability 1 / (2 sparsity) each, else 0.  At
    ///        least 1 (dense); default 3.
    ///
    ///    seed : Int - Optional
    ///        Seed for the random vectors.
    ///
    ///    indicator : Bool - Optional
    ///        Shows a progress bar.  Default True.
    ///
    ///    Returns
    ///    -------
    ///    Self
    ///
    #[new]
    #[pyo3(signature = (dims, weights=None, normalization_strength=None, sparsity=None, seed=None, indicator=true))]
    pub fn new(
        dims: usize,
        weights: Option<Vec<f32>>,
        normalization_strength: Option<f32>,
        sparsity: Option<f32>,
        seed: Option<u64>,
        indicator: bool
    ) -> PyResult<Self> {
        let d = FastRP::new(dims);
        let inner = FastRP {
            weights: weights.unwrap_or(d.weights),
            normalization_strength: normalization_strength.unwrap_or(d.normalization_strength),
            sparsity: sparsity.unwrap_or(d.sparsity),
            seed: seed.unwrap_or(d.seed),
            indicator,
            ..d
        };
        inner.validate()?;
        Ok(FastRPEmbedder { inner })
    }

    /// Simple Python representation
    pub fn __repr__(&self) -> String {
        format!("FastRPEmbedder<Dims={}, Weights={:?}, NormalizationStrength={}, Sparsity={}, Seed={}>",
                self.inner.dims, self.inner.weights, self.inner.normalization_strength,
                self.inner.sparsity, self.inner.seed)
    }

    ///    Embeds every node of the graph.
    ///
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to embed.
    ///
    ///    features : FeatureSet - Optional
    ///        Node features, built from the graph.  Without them the embeddings come from the
    ///        graph's structure alone.
    ///
    ///    feature_dims : Int - Optional
    ///        With features: how many of the dims (the last ones) start from the features, the
    ///        rest from the node itself; dims for features alone.  Default dims // 2 (at least 1).
    ///        Only valid with features.
    ///
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        Embeddings for every node, compared by cosine.
    ///
    #[pyo3(signature = (graph, features=None, feature_dims=None))]
    pub fn learn(
        &self,
        py: Python<'_>,
        graph: &Graph,
        features: Option<&FeatureSet>,
        feature_dims: Option<usize>
    ) -> PyResult<NodeEmbeddings> {
        let inner = &self.inner;
        let g = &graph.inner;
        let embeddings = match (features, feature_dims) {
            (None, Some(_)) => return Err(PyValueError::new_err("feature_dims needs features")),
            (None, None) => py.detach(|| inner.learn(g))?,
            (Some(fs), fd) => {
                let fd = fd.unwrap_or((inner.dims / 2).max(1));
                let fs = &fs.inner;
                py.detach(|| inner.learn_with_features(g, fs, fd))?
            }
        };
        Ok(NodeEmbeddings::from(embeddings))
    }
}

/// Computes embeddings from features using PPR
#[pyclass]
struct PPREmbedder {
    dims: usize,
    num_walks: usize,
    steps: f32,
    beta: f32,
    eps: f32
}

#[pymethods]
impl PPREmbedder {
    ///    Creates a PPREmbedder.  PPREmbedder constructs the local personal page rank for a node
    ///    and then performs a weighted blend of those features to construct a new embedding.
    ///    
    ///    Parameters
    ///    ----------
    ///    dims : Int
    ///        Dimension of the embedding space
    ///    
    ///    num_walks : Int
    ///        Number of walks for sampling the local neighborhood
    ///    
    ///    steps : Float
    ///        if steps ~ [0,1), uses restart probabilities to terminate. if steps ~[1, inf], uses
    ///        fixed length walks.
    ///    
    ///    beta : Float - Optional
    ///        Beta parameter to suppress higher degree nodes.
    ///
    ///        Default is 0.8
    ///    
    ///    eps : Float - Optional
    ///        Suppresses terms under eps.  
    ///
    ///        Default is 1e-5
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    #[pyo3(signature = (dims, num_walks, steps, beta=None, eps=None))]
    pub fn new(
        dims: usize,
        num_walks: usize, 
        steps: f32, 
        beta: Option<f32>, 
        eps: Option<f32>
    ) -> Self {
        PPREmbedder { 
            dims,
            num_walks,
            steps,
            beta: beta.unwrap_or(PPREmbed::DEFAULT_BETA),
            eps: eps.unwrap_or(PPREmbed::DEFAULT_EPS)
        }
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("PPREmbedder<Dims={}, NumWalks={}, Steps={:?}, Beta={}, EPS={}>",
                self.dims, self.num_walks, self.steps, self.beta, self.eps)
    }

    ///    Constructs Node Embeddings.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to use.
    ///    
    ///    features : FeatureSet
    ///        FeatureSet with original features for propagation.
    ///    
    ///    seed : Int - Optional
    ///        If provided, uses the random seed.  Otherwise, uses global seed.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings - Can throw exception
    ///    
    #[pyo3(signature = (graph, features, seed=None))]
    pub fn learn(&self, 
        graph: &Graph, 
        features: &mut FeatureSet,
        seed: Option<u64>
    ) -> PyResult<NodeEmbeddings> {
        let embedder = PPREmbed::new(self.dims, self.num_walks, self.steps, self.beta, self.eps,
                                     seed.unwrap_or(SEED))?;
        Ok(NodeEmbeddings::from(embedder.learn_features(&graph.inner, &mut features.inner)?))
    }

}

/// Computes node embeddings using InstantEmbeddings
#[pyclass]
struct InstantEmbeddings {
    embedder: IE
}

#[pymethods]
impl InstantEmbeddings {

    ///    Creates an InstantEmbeddings instance.  Instance embeddings construct topological
    ///    embeddings in graphs by using random walks to capturing local neighborhoods.  They're
    ///    fast, scalable, and perform well in practice.
    ///
    ///    This variant uses sampling to construct the local neighborhood, which can be faster when
    ///    nodes exist with high degree counts.
    ///    
    ///    Parameters
    ///    ----------
    ///    dims : Int
    ///        Dimension of the InstantEmbeddings.
    ///    
    ///    hashes : Int
    ///        Number of hashes to use for mapping a Node to embedding space.
    ///    
    ///    num_walks : Int
    ///        Number of walks to perform for sampling InstantEmbeddings.
    ///    
    ///    steps : Float
    ///        If steps ~ [0,1), uses restart probabilities to terminate. if steps ~[1, inf], uses
    ///        fixed length walks.
    ///    
    ///    beta : Float - Optional
    ///        Beta parameter to suppress higher degree nodes.
    ///
    ///        Default is 0.8
    ///    
    ///    seed : Int - Optional
    ///        
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    ///    
    #[staticmethod]
    #[pyo3(signature = (dims, hashes, num_walks, steps, beta=None, seed=None))]
    pub fn random_walk(
        dims: usize,
        hashes: usize,
        num_walks: usize, 
        steps: f32, 
        beta: Option<f32>,
        seed: Option<u64>
    ) -> PyResult<Self> {
        let estimator = Estimator::random_walk(num_walks, steps, beta.unwrap_or(Estimator::DEFAULT_BETA),
                                               seed.unwrap_or(SEED))?;
        Ok(InstantEmbeddings { embedder: IE { dims, hashes, estimator } })
    }

    ///    Creates an InstantEmbedding implementation using a sparse PPR estimation which is
    ///    deterministic.  This is usually faster (assuming a reasonable EPS) when the degree count
    ///    of the nodes are relatively low; when nodes have large numbers of degrees, it can be
    ///    substantially slower than sampling based approaches.
    ///    
    ///    Parameters
    ///    ----------
    ///    dims : Int
    ///        Dimension of the InstantEmbeddings.
    ///    
    ///    hashes : Int
    ///        Number of hashes to use for mapping a Node to embedding space.
    ///    
    ///    steps : Float
    ///        Restart probability for random walks.
    ///    
    ///    eps : Float - Optional
    ///        Tolerable error in PPR estimates.  
    ///
    ///        Default is 1e-5
    ///    
    ///    Returns
    ///    -------
    ///    Self - Can throw exception
    ///        
    ///    
    #[staticmethod]
    #[pyo3(signature = (dims, hashes, steps, eps=None))]
    pub fn sparse_ppr(
        dims: usize,
        hashes: usize,
        steps: f32, 
        eps: Option<f32>
    ) -> PyResult<Self> {
        let estimator = Estimator::sparse_ppr(steps, eps.unwrap_or(Estimator::DEFAULT_EPS))?;
        Ok(InstantEmbeddings { embedder: IE { dims, hashes, estimator } })
    }

    ///    Learns Instant Embeddings.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to learn instant embeddings on.
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings - Can throw exception
    ///        
    ///    
    pub fn learn(&self, 
        graph: &Graph, 
    ) -> PyResult<NodeEmbeddings> {
        Ok(NodeEmbeddings::from(self.embedder.learn(&graph.inner)?))
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("InstantEmbeddings<Dims={}, Hashes={}, Estimator={:?}>",
                self.embedder.dims, self.embedder.hashes, self.embedder.estimator)
    }

}

#[pyclass]
struct TournamentBuilder {
    tb: CoreTournamentBuilder
}

#[pymethods]
impl TournamentBuilder {
    ///    Creates a new tournament builder.  This will create a special graph which can be used to
    ///    compute Plakett-luce models.
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    pub fn new() -> Self {
        TournamentBuilder { tb: CoreTournamentBuilder::new() }
    }

    ///    Adds an outcome with a winner and a loser as well as its associated weight.  
    ///    
    ///    Parameters
    ///    ----------
    ///    winner : FQNode
    ///        Winner node.
    ///    
    ///    loser : FQNode
    ///        Loser node
    ///    
    ///    weight : Float
    ///        Relative weight
    ///    
    pub fn add_outcome(
        &mut self,
        winner: FQNode,
        loser: FQNode,
        weight: f32
    ) {
        self.tb.add_outcome((&winner.0, &winner.1), (&loser.0, &loser.1), weight);
    }

    ///    Adds a ordered list where teams in earlier positions out competed teams in later
    ///    positions.  For example, [Racer1, Racer3, Racer2], gets contructed as:
    ///    1. Racer1 > Racer3
    ///    2. Racer1 > Racer2
    ///    3. Racer3 > Racer2
    ///    
    ///    Parameters
    ///    ----------
    ///    order : List[FQNode]
    ///        Ordered list of fully qualified nodes where position demarcates ranking in
    ///        comparison to other nodes in the list.
    ///    
    ///    weight : Float
    ///        Overall weight to give list
    ///    
    pub fn add_ranked_outcomes(
        &mut self,
        order: Vec<FQNode>,
        weight: f32
    ) {
        self.tb.add_ranked_outcomes(&order, weight);
    }


    ///    Builds the tournament.
    ///    
    ///    Returns
    ///    -------
    ///    Tournament - Optional
    ///        Tournament object capturing orderings.
    ///    
    pub fn build(
        &mut self
    ) -> Option<Tournament> {
        self.tb.build().map(|inner| Tournament { inner })
    }

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("TournamentBuilder<Nodes={}, Outcomes={}>", self.tb.nodes(), self.tb.edges())
    }

}

#[pyclass]
struct Tournament {
    inner: CoreTournament
}

#[pymethods]
impl Tournament {

    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        let g = self.inner.graph();
        format!("Tournament<Nodes={}, Outcomes={}>", g.nodes(), g.edges())
    }

}

#[pyclass]
struct LSR {
    passes: usize
}

#[pymethods]
impl LSR {

    ///    Initializes a Luce Spectral Ranker instance.  Luce Spectral Ranking, or LSR, is a method
    ///    for learning placket-luce models from a given tournament. It's fast, scalable, and can
    ///    recover the original parameters with low error.
    ///    
    ///    Parameters
    ///    ----------
    ///    passes : Int
    ///        
    ///    
    ///    Returns
    ///    -------
    ///    Self
    ///        
    ///    
    #[new]
    pub fn new(passes: usize) -> Self {
        LSR { passes }
    }
    
    /// Simple Python representation 
    pub fn __repr__(&self) -> String {
        format!("LSR<Passes={}>", self.passes)
    }

    ///    Fits a Placket-Luce model to the provided tournament.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph representing the markovian state used by LSR models.  This graph is
    ///        constructed via the TournamentBuilder instance.
    ///    
    ///    team_norms : NodeEmbeddings
    ///        Captures the 
    ///    
    ///    indicator : Bool - Optional
    ///        
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings 
    ///        Logits for rankings
    ///    
    #[pyo3(signature = (tournament, indicator=None))]
    pub fn learn(
        &self,
        tournament: &Tournament,
        indicator: Option<bool>
    ) -> NodeEmbeddings {
        let lsr = ALSR { passes: self.passes };
        NodeEmbeddings::from(lsr.learn(&tournament.inner, indicator.unwrap_or(true)))
    }
}

#[pyclass]
struct ConnectedComponents {}

#[pymethods]
impl ConnectedComponents {

    ///    Computes the graph, looking for connected components.  This is only guaranteed to work
    ///    correctly for undirected graphs.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to find connected components in
    ///    
    ///    Returns
    ///    -------
    ///    NodeEmbeddings
    ///        NodeEmbeddings of 1 dimension where the value of the embedding references the
    ///        component id.  All nodes sharing the same component id are connected.
    ///    
    #[staticmethod]
    pub fn learn(graph: &Graph) -> PyResult<NodeEmbeddings> {
        Ok(NodeEmbeddings::from(connected_components(&graph.inner)?))
    }
    
    ///    Creates a subgraph of the largest K connected components.  Only guaranteed to work
    ///    for undirected graphs or bidirectionally edged graphs
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to find connected components in
    ///
    ///    k : Int
    ///        Graph to find connected components in
    ///    
    ///    Returns
    ///    -------
    ///    Graph
    ///        Returns a new graph with only the top K connected components
    ///    
    #[staticmethod]
    pub fn prune_largest_components(graph: &Graph, k: usize) -> Option<Graph> {
        graph.inner.prune_largest_components(k).map(Graph::from)
    }

}

#[pyclass]
struct RandomPath {
    rng: XorShiftRng
}

#[pymethods]
impl RandomPath {

    #[new]
    #[pyo3(signature = (seed=None))]
    pub fn new(seed: Option<u64>) -> Self {
        let rng = XorShiftRng::seed_from_u64(seed.unwrap_or(ROLLOUT_SEED));
        RandomPath { rng }
    }
    
    ///    Performs random walks on a graph and returns the full path of nodes visited.
    ///    
    ///    Parameters
    ///    ----------
    ///    graph : Graph
    ///        Graph to find connected components in
    ///
    ///    node : FQNode
    ///        Start Node for the random walks
    ///
    ///    counts : Positive Int
    ///        Number of random walks to run
    ///
    ///    restarts : Float
    ///        restarts ~ (0,1), determines the probability a random walk will terminate with
    ///        lower restarts resulting in longer walks.
    ///    
    ///    weighted : Bool 
    ///        Weighted versus unweighted sampling.
    ///        
    ///    
    ///    Returns
    ///    -------
    ///    List[List[FQNode]]
    ///        Provides a list of random walks with nodes traversed in order until termination.
    ///    
    pub fn rollout<>(
        &mut self,
        graph: &Graph, 
        node: FQNode,
        count: usize,
        restarts: f32, 
        weighted: bool,
    ) -> PyResult<Vec<Vec<FQNode>>> {
        let steps = Sample::new(restarts)
            .map_err(|_s| PyValueError::new_err("restarts must be between [0, inf)"))?;

        let vocab = graph.vocab.deref(); 
        let node_id = get_node_id(vocab, node.0, node.1)?;
        let outputs = seeded_rollouts(graph.graph.as_ref(), steps, weighted, node_id, count, &mut self.rng);

        let it = outputs.into_iter().map(|walk| walk.into_iter().map(|node_id| {
            convert_node_id_to_fqn(vocab, node_id)
        }).collect());

        Ok(it.collect())
    }

}


fn single_or_multistring(xs: &Bound<'_, PyAny>) -> PyResult<HashSet<String>> {
    // Try to extract a single string first.
    let mut hs = HashSet::new();
    if let Ok(s) = xs.extract::<String>() {
        hs.insert(s);
        Ok(hs)
    } else if let Ok(v) = xs.extract::<Vec<String>>() {
        v.into_iter().for_each(|s| { hs.insert(s); });
        Ok(hs)
    } else if let Ok(v) = xs.extract::<HashSet<String>>() {
        Ok(v)
    } else {
        Err(PyTypeError::new_err("Expected a string or a list of strings"))
    }
}

fn convert_filter_type(
    filter_type: Option<&Bound<'_, PyAny>>
) -> PyResult<Option<HashSet<String>>> {
    filter_type.map(|pa| single_or_multistring(pa)).transpose()
}

// Training shares embedding stores across rayon threads without locks, so keep the GIL on
// free-threaded interpreters rather than letting Python threads race on the same objects.
///    Writes embeddings in the format NodeEmbeddings.load reads, quickly: rows are formatted in
///    parallel with the GIL released.  For embeddings made outside cloverleaf, e.g. by numpy or
///    PyTorch, without building a NodeEmbeddings first.
///    
///    Parameters
///    ----------
///    path : str
///        Output path; a path ending in .gz is gzipped.
///    
///    keys : List[Tuple[str, str]] | Graph | FeatureSet
///        (node type, name) of each row; or a Graph for its nodes, or a FeatureSet for its
///        features, in id order (without building the list in Python).
///    
///    embeddings : 2-D float32 array
///        One row per key, as any object supporting the buffer protocol: a numpy array, or a
///        PyTorch tensor through tensor.cpu().numpy().
///    
///    comp_level : Int - Optional
///        Gzip compression level, for .gz paths.
///    
///    Returns
///    -------
///    () - Can throw exception
///    
#[pyfunction]
#[pyo3(signature = (path, keys, embeddings, comp_level=None))]
fn write_embeddings(
    py: Python<'_>,
    path: String,
    keys: &Bound<'_, PyAny>,
    embeddings: PyBuffer<f32>,
    comp_level: Option<u32>
) -> PyResult<()> {
    // Keys: a list of (type, name), or a Graph (its nodes) or FeatureSet (its features), whose
    // keys are taken in id order without building the list in Python.
    let keys: Vec<(String, String)> = if let Ok(graph) = keys.cast::<Graph>() {
        graph.borrow().vocab.iter().map(|(t, n)| (t.to_string(), n.to_string())).collect()
    } else if let Ok(features) = keys.cast::<FeatureSet>() {
        features.borrow().inner.store().get_vocab().iter().map(|(t, n)| (t.to_string(), n.to_string())).collect()
    } else {
        keys.extract()?
    };
    if embeddings.dimensions() != 2 {
        return Err(PyValueError::new_err(format!(
            "embeddings must be 2-D, got {} dimensions", embeddings.dimensions())))
    }
    let (rows, dims) = (embeddings.shape()[0], embeddings.shape()[1]);
    if rows != keys.len() {
        return Err(PyValueError::new_err(format!(
            "{} keys for {} rows of embeddings", keys.len(), rows)))
    }
    let values = embeddings.to_vec(py)?;
    py.detach(move || Ok(crate::io::write_embedding_matrix(&path, &keys, &values, dims, comp_level)?))
}

///    Each node's top-k personalised PageRank list, as PprRankLearner builds them: random walks
///    with restart from every node, following edges in proportion to their weight, score each
///    node reached count / (walks * degree^beta); a node's list is its top k other nodes,
///    weighted score^compression and normalised to sum to 1.
///    
///    Parameters
///    ----------
///    graph : Graph
///    k : Int
///        Length of each list.
///    walks : Int
///        Walks per node.
///    steps : Float
///        When steps ~ [0,1), the probability of stopping after each step.  When steps ~ [1,inf],
///        a fixed walk length.
///    beta : Float - Optional
///        Popularity discount.  Default is 0.8, as PprRankLearner.
///    compression : Float - Optional
///        Default is 1.
///    other_type_only : Bool - Optional
///        Only list nodes whose type differs from the start node's.  Default is False.
///    seed : Int - Optional
///    indicator : Bool - Optional
///        Whether to show a progress bar.  Default is True.
///    
///    Returns
///    -------
///    (Bytes, Bytes)
///        Node ids as little-endian int64 and weights as little-endian float32, each
///        graph.nodes() * k long: node v's list is entries v * k to (v + 1) * k, padded with
///        node 0 at weight 0.  Node ids are the graph's, in the order of graph.vocab().
///
#[pyfunction]
#[pyo3(signature = (graph, k, walks, steps, beta=None, compression=None, other_type_only=None, seed=None, indicator=None))]
fn ppr_lists<'py>(
    py: Python<'py>,
    graph: &Graph,
    k: usize,
    walks: usize,
    steps: f32,
    beta: Option<f32>,
    compression: Option<f32>,
    other_type_only: Option<bool>,
    seed: Option<u64>,
    indicator: Option<bool>
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let steps = Sample::steps(steps)
        .map_err(|_err| PyValueError::new_err("steps must be in (0, 1) or [1, inf)"))?;
    let d = crate::algos::pprrank::PprListOptions::new(k, walks, steps);
    let opts = crate::algos::pprrank::PprListOptions {
        beta: beta.unwrap_or(d.beta),
        compression: compression.unwrap_or(d.compression),
        other_type_only: other_type_only.unwrap_or(d.other_type_only),
        seed: seed.unwrap_or(SEED),
        indicator: indicator.unwrap_or(d.indicator),
        ..d
    };
    let named = &graph.inner;
    let (nodes, weights) = py.detach(|| crate::algos::pprrank::ppr_lists_named(named, &opts))?.into_parts();
    let node_bytes: Vec<u8> = nodes.iter().flat_map(|n| (*n as i64).to_le_bytes()).collect();
    let weight_bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok((PyBytes::new(py, &node_bytes), PyBytes::new(py, &weight_bytes)))
}

#[pymodule(gil_used = true)]
fn cloverleaf(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Graph>()?;
    m.add_function(wrap_pyfunction!(ppr_lists, m)?)?;
    m.add_class::<Distance>()?;
    m.add_class::<PoincareDistance>()?;
    m.add_class::<GraphBuilder>()?;
    m.add_class::<EdgeType>()?;
    m.add_class::<EmbeddingPropagator>()?;
    m.add_class::<DistanceEmbedder>()?;
    m.add_class::<ClusterLPAEmbedder>()?;
    m.add_class::<SLPAEmbedder>()?;
    m.add_class::<NodeEmbeddings>()?;
    m.add_class::<VocabIterator>()?;
    m.add_class::<EPLoss>()?;
    m.add_class::<PprRankLoss>()?;
    m.add_class::<OptimizerSpec>()?;
    m.add_class::<GraphAnn>()?;
    m.add_class::<EmbAnn>()?;
    m.add_class::<FeatureNamespace>()?;
    m.add_class::<FeatureSet>()?;
    m.add_class::<FeaturePropagator>()?;
    m.add_class::<FeatureAggregator>()?;
    m.add_class::<Query>()?;
    m.add_class::<RandomWalker>()?;
    m.add_class::<BiasedRandomWalker>()?;
    m.add_class::<SparsePPR>()?;
    m.add_class::<NeighborhoodAligner>()?;
    m.add_class::<NeighborhoodSampler>()?;
    m.add_class::<EmbeddingAligner>()?;
    m.add_class::<PprRankLearner>()?;
    m.add_class::<PageRank>()?;
    m.add_class::<Smci>()?;
    m.add_class::<VpcgEmbedder>()?;
    m.add_class::<FastRPEmbedder>()?;
    m.add_class::<VpcgFeatureMappings>()?;
    m.add_class::<FeatureWeight>()?;
    m.add_class::<PPREmbedder>()?;
    m.add_class::<InstantEmbeddings>()?;
    m.add_class::<LSR>()?;
    m.add_class::<TournamentBuilder>()?;
    m.add_class::<Tournament>()?;
    m.add_class::<ConnectedComponents>()?;
    m.add_class::<ListenerRule>()?;
    m.add_class::<LossWeighting>()?;
    m.add_class::<RandomPath>()?;
    m.add_class::<NodeEmbeddingsBuilder>()?;
    m.add_class::<NodeEmbedder>()?;
    m.add_class::<PolicyEvaluation>()?;
    m.add_function(wrap_pyfunction!(write_embeddings, m)?)?;
    Ok(())
}

#[cfg(test)]
mod binding_tests {
    //! Only exercise code paths that don't touch the Python C API: with the `extension-module`
    //! feature, libpython symbols are unresolved when linking test binaries.
    use super::*;

    /// Python indexing: -len..len is valid, everything else is out of range.
    #[test]
    fn test_resolve_index() {
        assert_eq!(resolve_index(0, 3), Some(0));
        assert_eq!(resolve_index(-1, 3), Some(2));
        assert_eq!(resolve_index(-3, 3), Some(0));
        assert_eq!(resolve_index(3, 3), None);
        assert_eq!(resolve_index(-4, 3), None);
        assert_eq!(resolve_index(-1, 0), None);
    }
}
