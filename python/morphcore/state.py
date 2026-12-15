"""Reactive state primitives (`State`, `Computed`, `Store`) for Python widgets & blocks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class State(Generic[T]):
    """Observable reactive value container with subscription and property binding."""

    def __init__(self, initial: T, name: str | None = None) -> None:
        self._value: T = initial
        self.name = name
        self._subscribers: list[Callable[[T], Any]] = []

    @property
    def value(self) -> T:
        return self._value

    @value.setter
    def value(self, new_val: T) -> None:
        self.set(new_val)

    def get(self) -> T:
        return self._value

    def set(self, new_val: T) -> T:
        if new_val == self._value:
            return self._value
        self._value = new_val
        for cb in list(self._subscribers):
            cb(self._value)
        return self._value

    def update(self, fn: Callable[[T], T]) -> T:
        return self.set(fn(self._value))

    def subscribe(
        self,
        callback: Callable[[T], Any],
        immediate: bool = False,
    ) -> Callable[[], None]:
        if callback not in self._subscribers:
            self._subscribers.append(callback)
        if immediate:
            callback(self._value)

        def _unsub() -> None:
            self.unsubscribe(callback)

        return _unsub

    def unsubscribe(self, callback: Callable[[T], Any]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def bind(self, target: Any, attr_or_fn: str | Callable[[Any, T], Any]) -> Callable[[], None]:
        """Bind state updates to either an attribute name or setter callable on `target`."""
        if callable(attr_or_fn):
            return self.subscribe(lambda val: attr_or_fn(target, val), immediate=True)
        return self.subscribe(lambda val: setattr(target, attr_or_fn, val), immediate=True)

    def __repr__(self) -> str:
        label = f"{self.name}=" if self.name else ""
        return f"State({label}{self._value!r})"


class Computed(Generic[T]):
    """Derived reactive value recomputed automatically when dependencies change."""

    def __init__(self, compute_fn: Callable[[], T], *deps: State[Any] | Computed[Any]) -> None:
        self._compute_fn = compute_fn
        self._deps = list(deps)
        self._subscribers: list[Callable[[T], Any]] = []
        self._value: T = self._compute_fn()
        self._unsubs: list[Callable[[], None]] = []
        for dep in self._deps:
            self._unsubs.append(dep.subscribe(self._on_dep_changed, immediate=False))

    def _on_dep_changed(self, _unused: Any) -> None:
        new_val = self._compute_fn()
        if new_val != self._value:
            self._value = new_val
            for cb in list(self._subscribers):
                cb(self._value)

    @property
    def value(self) -> T:
        return self._value

    def get(self) -> T:
        return self._value

    def subscribe(
        self,
        callback: Callable[[T], Any],
        immediate: bool = False,
    ) -> Callable[[], None]:
        if callback not in self._subscribers:
            self._subscribers.append(callback)
        if immediate:
            callback(self._value)

        def _unsub() -> None:
            self.unsubscribe(callback)

        return _unsub

    def unsubscribe(self, callback: Callable[[T], Any]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def dispose(self) -> None:
        for unsub in self._unsubs:
            unsub()
        self._unsubs.clear()
        self._subscribers.clear()


class Store:
    """Reactive state store backing complex views or blocks (`store.field_name`)."""

    def __init__(self, **initial_fields: Any) -> None:
        object.__setattr__(self, "_fields", {})
        object.__setattr__(self, "_listeners", [])
        fields: dict[str, State[Any]] = object.__getattribute__(self, "_fields")
        for key, val in initial_fields.items():
            st = State(val, name=key)
            st.subscribe(lambda _v, k=key: self._notify_change(k), immediate=False)
            fields[key] = st

    def _notify_change(self, key: str) -> None:
        snap = self.snapshot()
        listeners: list[Callable[[str, dict[str, Any]], Any]] = object.__getattribute__(self, "_listeners")
        for cb in list(listeners):
            cb(key, snap)

    def field(self, name: str, default: Any = None) -> State[Any]:
        fields: dict[str, State[Any]] = object.__getattribute__(self, "_fields")
        if name not in fields:
            st = State(default, name=name)
            st.subscribe(lambda _v, k=name: self._notify_change(k), immediate=False)
            fields[name] = st
        return fields[name]

    def set(self, name: str, value: Any) -> None:
        self.field(name).set(value)

    def snapshot(self) -> dict[str, Any]:
        fields: dict[str, State[Any]] = object.__getattribute__(self, "_fields")
        return {k: s.value for k, s in fields.items()}

    def subscribe(self, callback: Callable[[str, dict[str, Any]], Any]) -> Callable[[], None]:
        listeners: list[Callable[[str, dict[str, Any]], Any]] = object.__getattribute__(self, "_listeners")
        if callback not in listeners:
            listeners.append(callback)

        def _unsub() -> None:
            if callback in listeners:
                listeners.remove(callback)

        return _unsub

    def __getattr__(self, name: str) -> Any:
        fields: dict[str, State[Any]] = object.__getattribute__(self, "_fields")
        if name in fields:
            return fields[name].value
        raise AttributeError(f"Store has no field {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        self.field(name).set(value)
