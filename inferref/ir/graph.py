"""The runtime graph container (IR §8, §37).

``graph.json`` holds the operator list, the value records, and the external
trace inputs/outputs.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from inferref.ir.operator import OperatorRecord
from inferref.ir.tensor_value import TensorValueRecord
from inferref.ir.values import Value, value_from_dict, walk_tensor_refs


@dataclass(frozen=True)
class GraphIO:
    """A named external graph input or output (IR §37)."""

    name: str
    value: Value

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphIO:
        if not isinstance(data, Mapping):
            raise ValueError(
                f"GraphIO entry must be a JSON object, got {type(data).__name__}"
            )
        if "value" not in data:
            raise ValueError("GraphIO entry is missing required field 'value'")
        return cls(name=data.get("name", ""), value=value_from_dict(data["value"]))


@dataclass
class Graph:
    """Operators + values + external boundary (IR §8, §37)."""

    operators: list[OperatorRecord] = field(default_factory=list)
    values: list[TensorValueRecord] = field(default_factory=list)
    inputs: list[GraphIO] = field(default_factory=list)
    outputs: list[GraphIO] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._op_index: dict[int, OperatorRecord] = {}
        self._value_index: dict[int, TensorValueRecord] = {}
        self._value_order_index: dict[int, int] = {}
        self._value_index_stamp: tuple[list[TensorValueRecord], int] | None = None
        self._invalidate_lazy_indices()
        self.reindex()

    # -- indexing ---------------------------------------------------------

    def _invalidate_lazy_indices(self) -> None:
        """Clear all lazily constructed adjacency, order, and module caches."""
        self._ops_order_cache: tuple[OperatorRecord, ...] | None = None
        self._op_exec_indices_cache: tuple[int, ...] | None = None
        self._op_exec_ids_cache: tuple[int, ...] | None = None
        self._op_exec_rank_cache: dict[int, int] | None = None
        self._ops_order_stamp: tuple[list[OperatorRecord], int] | None = None

        self._op_inputs_cache: dict[int, tuple[int, ...]] | None = None
        self._value_consumers_cache: dict[int, tuple[int, ...]] | None = None
        self._io_adj_stamp: tuple[list[OperatorRecord], int] | None = None

        self._produced_by_op_cache: dict[int, tuple[int, ...]] | None = None
        self._effect_values_by_producer_cache: dict[int, tuple[int, ...]] | None = None
        self._produced_stamp: (
            tuple[list[OperatorRecord], int, list[TensorValueRecord], int] | None
        ) = None

        self._graph_output_ids_cache: frozenset[int] | None = None
        self._outputs_stamp: tuple[list[GraphIO], int] | None = None

        self._module_ops_cache: dict[int, tuple[int, ...]] | None = None
        self._module_ops_stamp: tuple[list[OperatorRecord], int] | None = None

    def reindex(self) -> None:
        """Rebuild the id lookup tables after mutating the record lists."""
        self._op_index = {op.id: op for op in self.operators}
        self._value_index = {v.id: v for v in self.values}
        self._value_order_index = {v.id: idx for idx, v in enumerate(self.values)}
        self._value_index_stamp = (self.values, len(self.values))
        self._invalidate_lazy_indices()

    def _ensure_value_index(self) -> None:
        stamp = self._value_index_stamp
        if stamp is None or stamp[0] is not self.values or stamp[1] != len(self.values):
            self._value_index = {v.id: v for v in self.values}
            self._value_order_index = {v.id: idx for idx, v in enumerate(self.values)}
            self._value_index_stamp = (self.values, len(self.values))

    def op(self, op_id: int) -> OperatorRecord:
        """Return the operator with ``op_id`` (raises :class:`KeyError`)."""
        return self._op_index[op_id]

    def value(self, value_id: int) -> TensorValueRecord:
        """Return the tensor value with ``value_id`` (raises :class:`KeyError`)."""
        return self._value_index[value_id]

    def has_op(self, op_id: int) -> bool:
        return op_id in self._op_index

    def has_value(self, value_id: int) -> bool:
        return value_id in self._value_index

    # -- lazy indices -----------------------------------------------------

    def _ensure_ops_order(self) -> tuple[OperatorRecord, ...]:
        stamp = self._ops_order_stamp
        if (
            self._ops_order_cache is not None
            and self._op_exec_indices_cache is not None
            and self._op_exec_ids_cache is not None
            and stamp is not None
            and stamp[0] is self.operators
            and stamp[1] == len(self.operators)
        ):
            return self._ops_order_cache
        ordered = tuple(sorted(self.operators, key=lambda o: o.execution_index))
        self._ops_order_cache = ordered
        self._op_exec_indices_cache = tuple(op.execution_index for op in ordered)
        self._op_exec_ids_cache = tuple(op.id for op in ordered)
        self._op_exec_rank_cache = {op.id: idx for idx, op in enumerate(ordered)}
        self._ops_order_stamp = (self.operators, len(self.operators))
        return ordered

    def op_ids_in_execution_span(
        self, first_execution_index: int, last_execution_index: int
    ) -> tuple[int, ...]:
        """Return operator ids in execution order with ``first <= execution_index <= last``."""
        if first_execution_index > last_execution_index:
            return ()
        self._ensure_ops_order()
        assert self._op_exec_indices_cache is not None
        assert self._op_exec_ids_cache is not None
        start = bisect_left(self._op_exec_indices_cache, first_execution_index)
        end = bisect_right(self._op_exec_indices_cache, last_execution_index)
        return self._op_exec_ids_cache[start:end]

    def op_execution_rank_index(self) -> dict[int, int]:
        """Map ``op.id`` to its position in execution order."""
        self._ensure_ops_order()
        assert self._op_exec_rank_cache is not None
        return self._op_exec_rank_cache

    @staticmethod
    def _compute_op_input_value_ids(op: OperatorRecord) -> tuple[int, ...]:
        seen: dict[int, None] = {}
        for arg in op.positional_args:
            for ref in walk_tensor_refs(arg):
                seen.setdefault(ref.value_id, None)
        for arg in op.keyword_args.values():
            for ref in walk_tensor_refs(arg):
                seen.setdefault(ref.value_id, None)
        return tuple(seen)

    def _ensure_input_consumer_indices(
        self,
    ) -> tuple[dict[int, tuple[int, ...]], dict[int, tuple[int, ...]]]:
        stamp = self._io_adj_stamp
        if (
            self._op_inputs_cache is not None
            and self._value_consumers_cache is not None
            and stamp is not None
            and stamp[0] is self.operators
            and stamp[1] == len(self.operators)
        ):
            return self._op_inputs_cache, self._value_consumers_cache
        op_inputs: dict[int, tuple[int, ...]] = {}
        consumers_lists: dict[int, list[int]] = {}
        for op in self.operators:
            vids = self._compute_op_input_value_ids(op)
            op_inputs[op.id] = vids
            for vid in vids:
                consumers_lists.setdefault(vid, []).append(op.id)
        value_consumers = {vid: tuple(cids) for vid, cids in consumers_lists.items()}
        self._op_inputs_cache = op_inputs
        self._value_consumers_cache = value_consumers
        self._io_adj_stamp = (self.operators, len(self.operators))
        return op_inputs, value_consumers

    def op_input_value_ids_cached(self, op: OperatorRecord) -> tuple[int, ...]:
        """Cached tuple of tensor value ids consumed by ``op`` in argument order."""
        op_inputs, _ = self._ensure_input_consumer_indices()
        if self._op_index.get(op.id) is op:
            cached = op_inputs.get(op.id)
            if cached is not None:
                return cached
        return self._compute_op_input_value_ids(op)

    def value_consumers_index(self) -> dict[int, tuple[int, ...]]:
        """Map ``value_id`` to consumer operator ids derived from operator arguments."""
        return self._ensure_input_consumer_indices()[1]

    def _ensure_produced_index(
        self,
    ) -> tuple[dict[int, tuple[int, ...]], dict[int, tuple[int, ...]]]:
        stamp = self._produced_stamp
        if (
            self._produced_by_op_cache is not None
            and self._effect_values_by_producer_cache is not None
            and stamp is not None
            and stamp[0] is self.operators
            and stamp[1] == len(self.operators)
            and stamp[2] is self.values
            and stamp[3] == len(self.values)
        ):
            return self._produced_by_op_cache, self._effect_values_by_producer_cache
        values_by_producer_lists: dict[int, list[int]] = {}
        for value in self.values:
            producer = value.producer
            if producer is not None:
                values_by_producer_lists.setdefault(producer, []).append(value.id)
        effect_by_producer = {
            pid: tuple(vids) for pid, vids in values_by_producer_lists.items()
        }
        produced_by_op: dict[int, tuple[int, ...]] = {}
        for op in self.operators:
            explicit = self.op_output_value_ids(op)
            extras = effect_by_producer.get(op.id)
            if not extras:
                produced_by_op[op.id] = tuple(explicit)
            else:
                seen = set(explicit)
                effect = [vid for vid in extras if vid not in seen]
                produced_by_op[op.id] = tuple(explicit + effect)
        self._produced_by_op_cache = produced_by_op
        self._effect_values_by_producer_cache = effect_by_producer
        self._produced_stamp = (
            self.operators,
            len(self.operators),
            self.values,
            len(self.values),
        )
        return produced_by_op, effect_by_producer

    def produced_value_ids_cached(self, op: OperatorRecord) -> tuple[int, ...]:
        """Cached tuple of value ids produced explicitly or via storage mutation effects."""
        produced_by_op, effect_by_producer = self._ensure_produced_index()
        if self._op_index.get(op.id) is op:
            cached = produced_by_op.get(op.id)
            if cached is not None:
                return cached
        explicit = self.op_output_value_ids(op)
        extras = effect_by_producer.get(op.id)
        if not extras:
            return tuple(explicit)
        seen = set(explicit)
        return tuple(explicit + [vid for vid in extras if vid not in seen])

    def graph_output_value_ids(self) -> frozenset[int]:
        """All tensor value ids referenced by external ``self.outputs``."""
        stamp = self._outputs_stamp
        if (
            self._graph_output_ids_cache is not None
            and stamp is not None
            and stamp[0] is self.outputs
            and stamp[1] == len(self.outputs)
        ):
            return self._graph_output_ids_cache
        output_ids: set[int] = set()
        for io in self.outputs:
            for ref in walk_tensor_refs(io.value):
                output_ids.add(ref.value_id)
        cached = frozenset(output_ids)
        self._graph_output_ids_cache = cached
        self._outputs_stamp = (self.outputs, len(self.outputs))
        return cached

    def _ensure_module_ops_index(self) -> dict[int, tuple[int, ...]]:
        stamp = self._module_ops_stamp
        if (
            self._module_ops_cache is not None
            and stamp is not None
            and stamp[0] is self.operators
            and stamp[1] == len(self.operators)
        ):
            return self._module_ops_cache
        by_module: dict[int, list[int]] = {}
        for op in self._ensure_ops_order():
            if not op.module_stack:
                continue
            for mid in dict.fromkeys(op.module_stack):
                by_module.setdefault(mid, []).append(op.id)
        cached = {mid: tuple(op_ids) for mid, op_ids in by_module.items()}
        self._module_ops_cache = cached
        self._module_ops_stamp = (self.operators, len(self.operators))
        return cached

    def module_op_ids(self, module_id: int) -> tuple[int, ...]:
        """Operator ids in execution order whose ``module_stack`` contains ``module_id``."""
        return self._ensure_module_ops_index().get(module_id, ())

    # -- traversal --------------------------------------------------------

    def ops_in_execution_order(self) -> list[OperatorRecord]:
        """Operators sorted by ``execution_index`` (IR §7)."""
        return list(self._ensure_ops_order())

    def op_input_value_ids(self, op: OperatorRecord) -> list[int]:
        """Every tensor value id consumed by ``op``, in argument order."""
        return list(self.op_input_value_ids_cached(op))

    def op_output_value_ids(self, op: OperatorRecord) -> list[int]:
        """Every tensor value id produced by ``op``, in result order."""
        seen: dict[int, None] = {}
        for ref in walk_tensor_refs(op.result):
            seen.setdefault(ref.value_id, None)
        return list(seen)

    def iter_values(self) -> Iterator[TensorValueRecord]:
        return iter(self.values)

    # -- serialisation ----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": [i.to_dict() for i in self.inputs],
            "outputs": [o.to_dict() for o in self.outputs],
            "operators": [o.to_dict() for o in self.operators],
            "values": [v.to_dict() for v in self.values],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Graph:
        if not isinstance(data, Mapping):
            raise ValueError(
                f"graph.json must be a JSON object, got {type(data).__name__}"
            )
        operators_raw = data.get("operators", ())
        values_raw = data.get("values", ())
        inputs_raw = data.get("inputs", ())
        outputs_raw = data.get("outputs", ())
        for field_name, raw in (
            ("operators", operators_raw),
            ("values", values_raw),
            ("inputs", inputs_raw),
            ("outputs", outputs_raw),
        ):
            if not isinstance(raw, (list, tuple)):
                raise ValueError(
                    f"graph.json field {field_name!r} must be a list, got {type(raw).__name__}"
                )
        return cls(
            operators=[OperatorRecord.from_dict(o) for o in operators_raw],
            values=[TensorValueRecord.from_dict(v) for v in values_raw],
            inputs=[GraphIO.from_dict(i) for i in inputs_raw],
            outputs=[GraphIO.from_dict(o) for o in outputs_raw],
        )

    # -- derived ----------------------------------------------------------

    def derived_links(self) -> tuple[dict[int, int], dict[int, list[int]]]:
        """Derive producer and consumer maps from operators and effects.

        A mutating operator produces more than its Python return object.  It
        also produces a new generation of the entire aliased storage.  A later
        read through the base tensor therefore has a real producer even when
        the operator returned only the written view::

            cache[:, :, pos].copy_(key)   # result is the target view
            live = cache[:, :, :end]      # base tensor at the new generation

        Without this effect edge, ``live`` looks like an external graph input
        and mutation regions cannot have a truthful boundary.  Explicit
        operator results win; mutation effects only fill values that otherwise
        have no producer, so a downstream view keeps its own producing op.
        """
        producers: dict[int, int] = {}
        consumers: dict[int, list[int]] = {}
        ordered_ops = self._ensure_ops_order()
        for op in ordered_ops:
            for vid in self.op_input_value_ids_cached(op):
                consumers.setdefault(vid, []).append(op.id)
            for vid in self.op_output_value_ids(op):
                producers.setdefault(vid, op.id)

        values_by_generation: dict[tuple[int, int], list[int]] = {}
        for value in self.values:
            if value.storage_id is None:
                continue
            values_by_generation.setdefault(
                (value.storage_id, value.storage_version), []
            ).append(value.id)

        for op in ordered_ops:
            for mutation in op.effects.mutated_storages:
                for vid in values_by_generation.get(
                    (mutation.storage_id, mutation.version_after), ()
                ):
                    producers.setdefault(vid, op.id)
        return producers, consumers

    def produced_value_ids(self, op: OperatorRecord) -> list[int]:
        """Values produced explicitly or through a storage mutation effect."""
        return list(self.produced_value_ids_cached(op))

    def recompute_links(self) -> None:
        """Recompute ``producer`` / ``consumers`` from the operator list.

        Producer/consumer links are derived data; recomputing them keeps
        validation invariants 4 and 5 (IR §48) satisfied after edits.
        """
        self._invalidate_lazy_indices()
        producers, consumers = self.derived_links()
        for value in self.values:
            object.__setattr__(value, "producer", producers.get(value.id))
            object.__setattr__(value, "consumers", tuple(consumers.get(value.id, ())))
        self._invalidate_lazy_indices()

    def values_for(self, value_ids: Iterable[int]) -> list[TensorValueRecord]:
        """Look up several values, skipping ids that are not present."""
        return [self._value_index[v] for v in value_ids if v in self._value_index]

    def values_in_order(self, value_ids: Iterable[int]) -> list[TensorValueRecord]:
        """Look up present ``value_ids`` in original ``self.values`` order."""
        self._ensure_value_index()
        seen: set[int] = set()
        ordered_ids: list[int] = []
        for vid in value_ids:
            if vid in self._value_index and vid not in seen:
                seen.add(vid)
                ordered_ids.append(vid)
        ordered_ids.sort(key=self._value_order_index.__getitem__)
        return [self._value_index[vid] for vid in ordered_ids]
