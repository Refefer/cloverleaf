"""Typed training settings, with the names and shapes of cloverleaf's Python API (`EPLoss`,
`Optimizer`, `LossWeighting`, `Negatives`, `PprLists`, `ListSample`): each choice is an object
that carries its own settings, built by a static constructor, e.g.

    EPLoss.starspace(gamma=1.0, negatives=6)
    EPLoss.lambdarank(temperature=0.4, lists=PprLists(k=100, walks=2000, steps=3),
                      negatives=Negatives.pool(2048), sample=ListSample.by_weight(10))
    Optimizer.rowwise_adagrad()

`parse` reads the same expressions from text, for the command line.
"""
import ast
import math
from dataclasses import asdict, dataclass, fields, is_dataclass


def _positive(what, value):
    if not (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0):
        raise ValueError(f"{what} must be finite and positive, got {value!r}")
    return float(value)


def _count(what, value, least=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{what} must be an int >= {least}, got {value!r}")
    return value


class Negatives:
    """The negatives of InfoNCE and the listwise losses."""

    @staticmethod
    def sampled(n):
        """`n` random negatives per anchor, drawn as every loss's negatives are."""
        return SampledNegatives(_count("negatives", n))

    @staticmethod
    def pool(size):
        """Every node of a per-batch pool of `size` nodes (drawn uniformly, or in equal shares
        per type with negative_types), other than the anchor, nodes of a type it may not draw,
        and the loss's own exclusions."""
        return PoolNegatives(_count("pool size", size))


@dataclass(frozen=True)
class SampledNegatives(Negatives):
    n: int


@dataclass(frozen=True)
class PoolNegatives(Negatives):
    size: int


class ListSample:
    """How many of a PPR list's entries a listwise loss uses each time a node is trained on,
    drawn without replacement."""

    @staticmethod
    def by_weight(m):
        """`m` entries in proportion to their PPR weight."""
        return WeightedListSample(_count("sample", m))

    @staticmethod
    def uniform(m):
        """`m` entries uniformly."""
        return UniformListSample(_count("sample", m))


@dataclass(frozen=True)
class WeightedListSample(ListSample):
    m: int


@dataclass(frozen=True)
class UniformListSample(ListSample):
    m: int


@dataclass(frozen=True)
class PprLists:
    """The personalised PageRank lists a listwise loss trains on (cloverleaf.ppr_lists)."""
    k: int                          # list length
    walks: int                      # random walks per node
    steps: float                    # below 1: the restart probability; a whole number: the walk length
    beta: float = 0.8               # the popularity discount, scores / degree^beta
    compression: float = 1.0        # weights are score^compression, normalised
    other_type_only: bool = False   # only nodes of another type than the start node's

    def __post_init__(self):
        _count("k", self.k)
        _count("walks", self.walks)
        if not (0 < self.steps < 1 or (self.steps >= 1 and float(self.steps).is_integer())):
            raise ValueError(f"steps must be in (0, 1) or a whole number >= 1, got {self.steps!r}")


class EPLoss:
    """The loss.  Reconstruction losses compare h~(v), pooled from v's neighbours, with h(v) and
    negatives; the listwise losses score h(v) against its PPR list."""

    @staticmethod
    def margin(gamma, negatives=1):
        return Margin(float(gamma), max(int(negatives), 1))

    @staticmethod
    def contrastive(positive_margin, negative_margin, negatives):
        return Contrastive(float(positive_margin), float(negative_margin), max(int(negatives), 1))

    @staticmethod
    def starspace(gamma, negatives):
        return StarSpace(float(gamma), max(int(negatives), 1))

    @staticmethod
    def rank(tau, negatives):
        return Rank(float(tau), max(int(negatives), 1))

    @staticmethod
    def rankspace(tau, negatives):
        return RankSpace(float(tau), max(int(negatives), 1))

    @staticmethod
    def ppr(gamma, negatives, restart_p):
        return Ppr(float(gamma), max(int(negatives), 1), float(restart_p))

    @staticmethod
    def infonce(temperature, negatives, mask_neighbours=False):
        return InfoNCE(_positive("temperature", temperature), _negatives(negatives), bool(mask_neighbours))

    @staticmethod
    def listnet(temperature, lists, negatives, passive=False, sample=None):
        return _listwise(ListNet(bool(passive)), temperature, lists, negatives, sample)

    @staticmethod
    def listmle(temperature, lists, negatives, sample=None):
        return _listwise(ListMLE(), temperature, lists, negatives, sample)

    @staticmethod
    def approxndcg(temperature, lists, negatives, sample=None):
        return _listwise(ApproxNdcg(), temperature, lists, negatives, sample)

    @staticmethod
    def lambdarank(temperature, lists, negatives, sample=None):
        return _listwise(LambdaRank(), temperature, lists, negatives, sample)


def _negatives(negatives):
    if not isinstance(negatives, Negatives):
        raise ValueError(f"negatives must be Negatives.sampled(n) or Negatives.pool(size), got {negatives!r}")
    return negatives


def _listwise(objective, temperature, lists, negatives, sample):
    if not isinstance(lists, PprLists):
        raise ValueError(f"lists must be a PprLists, got {lists!r}")
    if sample is not None:
        if not isinstance(sample, ListSample):
            raise ValueError(f"sample must be ListSample.by_weight(m), ListSample.uniform(m) or None, got {sample!r}")
        if sample.m > lists.k:
            raise ValueError(f"sample must be at most the lists' k ({lists.k}), got {sample.m}")
    return Listwise(objective, _positive("temperature", temperature), _negatives(negatives), lists, sample)


@dataclass(frozen=True)
class Margin(EPLoss):
    gamma: float
    negatives: int


@dataclass(frozen=True)
class Contrastive(EPLoss):
    positive_margin: float
    negative_margin: float
    negatives: int


@dataclass(frozen=True)
class StarSpace(EPLoss):
    gamma: float
    negatives: int


@dataclass(frozen=True)
class Rank(EPLoss):
    tau: float
    negatives: int


@dataclass(frozen=True)
class RankSpace(EPLoss):
    tau: float
    negatives: int


@dataclass(frozen=True)
class Ppr(EPLoss):
    gamma: float
    negatives: int
    restart_p: float


@dataclass(frozen=True)
class InfoNCE(EPLoss):
    temperature: float
    negatives: Negatives
    mask_neighbours: bool


@dataclass(frozen=True)
class ListNet:
    passive: bool


@dataclass(frozen=True)
class ListMLE:
    pass


@dataclass(frozen=True)
class ApproxNdcg:
    pass


@dataclass(frozen=True)
class LambdaRank:
    pass


@dataclass(frozen=True)
class Listwise(EPLoss):
    objective: object       # ListNet, ListMLE, ApproxNdcg or LambdaRank
    temperature: float
    negatives: Negatives
    lists: PprLists
    sample: object          # a ListSample, or None for the whole list


class Optimizer:
    """The feature table's optimiser.  All are sparse: only rows with a gradient are updated."""

    @staticmethod
    def adam():
        return Adam()

    @staticmethod
    def adamw(weight_decay=0.001):
        """Adam, and once per pass every row is multiplied by exp(-m * weight_decay), m the
        learning rate schedule's multiplier there."""
        if not (isinstance(weight_decay, (int, float)) and math.isfinite(weight_decay) and weight_decay >= 0):
            raise ValueError(f"weight_decay must be finite and non-negative, got {weight_decay!r}")
        return AdamW(float(weight_decay))

    @staticmethod
    def rowwise_adam():
        """Adam with one second moment per row rather than per coordinate."""
        return RowwiseAdam()

    @staticmethod
    def rowwise_adagrad():
        """One accumulated squared gradient per row."""
        return RowwiseAdagrad()


@dataclass(frozen=True)
class Adam(Optimizer):
    pass


@dataclass(frozen=True)
class AdamW(Optimizer):
    weight_decay: float


@dataclass(frozen=True)
class RowwiseAdam(Optimizer):
    pass


@dataclass(frozen=True)
class RowwiseAdagrad(Optimizer):
    pass


class LossWeighting:
    """Divides each node's loss by a function of its degree."""

    @staticmethod
    def Log():
        """loss / ln(1 + degree)"""
        return DegreeLog()

    @staticmethod
    def Exponential(weight):
        """loss / degree^weight"""
        return DegreeExponential(float(weight))


@dataclass(frozen=True)
class DegreeLog(LossWeighting):
    pass


@dataclass(frozen=True)
class DegreeExponential(LossWeighting):
    weight: float


# Text forms, for the command line and the settings file: the constructor calls above, e.g.
# "starspace(gamma=1.0, negatives=6)" or "EPLoss.starspace(1.0, 6)".

_CONSTRUCTORS = {
    "loss": {**{name: getattr(EPLoss, name) for name in (
                 "margin", "contrastive", "starspace", "rank", "rankspace", "ppr", "infonce", "listnet",
                 "listmle", "approxndcg", "lambdarank")},
             "sampled": Negatives.sampled, "pool": Negatives.pool, "PprLists": PprLists,
             "by_weight": ListSample.by_weight, "uniform": ListSample.uniform},
    "optimizer": {name: getattr(Optimizer, name) for name in ("adam", "adamw", "rowwise_adam", "rowwise_adagrad")},
    "loss_weighting": {"Log": LossWeighting.Log, "Exponential": LossWeighting.Exponential},
}
_OWNERS = {"EPLoss", "Negatives", "ListSample", "Optimizer", "LossWeighting"}


def parse(kind, text):
    """The object `text` constructs: kind "loss", "optimizer" or "loss_weighting".  Only the
    constructors of that kind may be called, with literal arguments."""
    constructors = _CONSTRUCTORS[kind]

    def build(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            return -node.operand.value
        if isinstance(node, ast.Name) and node.id in ("true", "false"):
            return node.id == "true"
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in _OWNERS \
                else f.id if isinstance(f, ast.Name) else None
            if name not in constructors:
                raise ValueError(f"{kind}: unknown constructor in {text!r}; one of {', '.join(constructors)}")
            return constructors[name](*[build(a) for a in node.args],
                                      **{k.arg: build(k.value) for k in node.keywords})
        raise ValueError(f"{kind}: can't read {text!r}")

    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as e:
        raise ValueError(f"{kind}: can't read {text!r}: {e.msg}") from None
    if isinstance(tree, ast.Name) and tree.id in constructors:      # "adam" for "adam()"
        return constructors[tree.id]()
    value = build(tree)
    if isinstance(value, (bool, int, float, str)) or value is None:
        raise ValueError(f"{kind}: {text!r} isn't one of {', '.join(constructors)}")
    return value


_NAMES = {Margin: "margin", Contrastive: "contrastive", StarSpace: "starspace", Rank: "rank",
          RankSpace: "rankspace", Ppr: "ppr", InfoNCE: "infonce", SampledNegatives: "sampled",
          PoolNegatives: "pool", WeightedListSample: "by_weight", UniformListSample: "uniform",
          PprLists: "PprLists", Adam: "adam", AdamW: "adamw", RowwiseAdam: "rowwise_adam",
          RowwiseAdagrad: "rowwise_adagrad", DegreeLog: "Log", DegreeExponential: "Exponential",
          ListNet: "listnet", ListMLE: "listmle", ApproxNdcg: "approxndcg", LambdaRank: "lambdarank"}


def text(value):
    """The expression `parse` reads back into `value`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, Listwise):
        args = {**asdict_shallow(value.objective), "temperature": value.temperature, "lists": value.lists,
                "negatives": value.negatives}
        if value.sample is not None:
            args["sample"] = value.sample
        return f"{_NAMES[type(value.objective)]}({', '.join(f'{k}={text(v)}' for k, v in args.items())})"
    return f"{_NAMES[type(value)]}({', '.join(f'{k}={text(v)}' for k, v in asdict_shallow(value).items())})"


def asdict_shallow(value):
    return {f.name: getattr(value, f.name) for f in fields(value)} if is_dataclass(value) else {}


# The settings file's form: plain values, each typed setting a dict tagged with its "type".
# cloverleaf's EmbeddingPropagator.settings() / from_settings() use the same one.

_LISTWISE = {ListNet: "listnet", ListMLE: "listmle", ApproxNdcg: "approxndcg", LambdaRank: "lambdarank"}
_TAGS = {Margin: "margin", Contrastive: "contrastive", StarSpace: "starspace", Rank: "rank",
         RankSpace: "rankspace", Ppr: "ppr", InfoNCE: "infonce", SampledNegatives: "sampled",
         PoolNegatives: "pool", WeightedListSample: "by_weight", UniformListSample: "uniform",
         Adam: "adam", AdamW: "adamw", RowwiseAdam: "rowwise_adam", RowwiseAdagrad: "rowwise_adagrad",
         DegreeLog: "log", DegreeExponential: "exponential"}
_JSON_CONSTRUCTORS = {
    "loss": {**{name: getattr(EPLoss, name) for name in (
        "margin", "contrastive", "starspace", "rank", "rankspace", "ppr", "infonce", "listnet", "listmle",
        "approxndcg", "lambdarank")}},
    "negatives": {"sampled": Negatives.sampled, "pool": Negatives.pool},
    "sample": {"by_weight": ListSample.by_weight, "uniform": ListSample.uniform},
    "optimizer": {name: getattr(Optimizer, name) for name in ("adam", "adamw", "rowwise_adam", "rowwise_adagrad")},
    "loss_weighting": {"log": LossWeighting.Log, "exponential": LossWeighting.Exponential},
}


def to_json(value):
    """A typed setting as plain values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, PprLists):
        return asdict_shallow(value)
    if isinstance(value, Listwise):
        out = {"type": _LISTWISE[type(value.objective)], "temperature": value.temperature,
               "lists": to_json(value.lists), "negatives": to_json(value.negatives), "sample": to_json(value.sample)}
        out.update(asdict_shallow(value.objective))
        return out
    return {"type": _TAGS[type(value)], **{k: to_json(v) for k, v in asdict_shallow(value).items()}}


def from_json(kind, value):
    """The typed setting `to_json` wrote: kind "loss", "optimizer" or "loss_weighting"."""
    if value is None:
        return None
    constructors = _JSON_CONSTRUCTORS[kind]
    if not isinstance(value, dict) or value.get("type") not in constructors:
        raise ValueError(f"{kind}: expected a dict with \"type\" one of {', '.join(constructors)}, got {value!r}")
    args = {k: v for k, v in value.items() if k != "type"}
    if "negatives" in args and kind == "loss" and isinstance(args["negatives"], dict):
        args["negatives"] = from_json("negatives", args["negatives"])
    if "sample" in args:
        args["sample"] = from_json("sample", args["sample"])
    if "lists" in args:
        if not isinstance(args["lists"], dict):
            raise ValueError(f"{kind}: lists must be a dict of PprLists settings, got {args['lists']!r}")
        args["lists"] = PprLists(**args["lists"])
    try:
        return constructors[value["type"]](**args)
    except TypeError as e:
        raise ValueError(f"{kind} {value['type']!r}: {e}") from None
