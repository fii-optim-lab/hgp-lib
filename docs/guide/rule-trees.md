# Rule Trees

A rule is a tree of nodes.
Operators ([`And`](../api/rules.md#hgp_lib.rules.operators.And), [`Or`](../api/rules.md#hgp_lib.rules.operators.Or)) combine subrules, and literals ([`Literal`](../api/rules.md#hgp_lib.rules.literals.Literal)) test a single feature.
Any node can be negated.

```python
from hgp_lib.rules import And, Or, Literal

rule = And([
    Literal(value=0),
    Or([Literal(value=1, negated=True), Literal(value=2)]),
    Literal(value=3),
])
# And(0, Or(~1, 2), 3)
```

Rules only describe the logical structure.
Evaluating them against data is the job of an evaluation backend, see [Evaluation](evaluation.md).

The `rules` module is on the hot path.
Every candidate rule is evaluated against the data on every epoch, so the module is built for speed rather than safety.
This page describes the choices that make it fast.

## No runtime validation

Nodes do not check their inputs.
Operators assume they hold valid subrules, literals assume a valid feature index, and shapes are never checked.
The genetic operators that build rules are responsible for keeping them well-formed.
This removes per-node branching and lets evaluation stay tight.

## Slotted nodes

[`Rule`](../api/rules.md#hgp_lib.rules.rules.Rule) defines `__slots__` for its four fields (`subrules`, `parent`, `value`, `negated`).
Slots drop the per-instance `__dict__`, which lowers memory per node and speeds up attribute access.
With populations of many rules, each holding many nodes, this adds up.
