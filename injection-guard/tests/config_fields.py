"""Config field names of Halo's training scripts, read from source with ``ast`` (nothing is imported).

Halo parses a training YAML into the dataclasses a script hands to ``parse_script_args`` and refuses any
key none of them declares (``halo/configs/parser.py``). Those dataclasses mix Halo classes with TRL's and
transformers' (``SFTConfig``, ``DPOConfig``, ``ModelConfig``, ``TrainingArguments``). Halo's classes are read
from a Halo checkout; the TRL and transformers classes come from ``tests/fixtures/upstream_config_fields.json``,
which ``tests/fixtures/make_upstream_config_fields.py`` extracts with this same module from the exact wheels
Halo's ``uv.lock`` pins.

A field is an annotated class attribute that is not a ``ClassVar`` and not ``field(init=False)``; inherited
fields come first and a subclass redeclaration wins. ``Literal`` choices are resolved through module-level
aliases (``BalancingMode = Literal[...]``) and imports.
"""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class FieldInfo:
    name: str
    owner: str            # "package.module:Class"
    file: str             # path relative to the package root, e.g. "halo/configs/sft.py"
    line: int
    annotation: str
    init: bool
    choices: tuple | None

    def citation(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass
class _Module:
    name: str
    file: str
    is_package: bool
    tree: ast.Module
    classes: dict[str, ast.ClassDef]
    imports: dict[str, tuple[str, str | None]]   # local name -> (module, attribute or None for `import x`)
    aliases: dict[str, ast.expr]                  # module-level `X = ...` / `X: T = ...` / `type X = ...`


def _is_classvar(ann: ast.expr) -> bool:
    node = ann.value if isinstance(ann, ast.Subscript) else ann
    return (isinstance(node, ast.Name) and node.id == "ClassVar") or (
        isinstance(node, ast.Attribute) and node.attr == "ClassVar")


def _init_flag(value: ast.expr | None) -> bool:
    if isinstance(value, ast.Call):
        fn = value.func
        name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
        if name == "field":
            for kw in value.keywords:
                if kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    return False
    return True


class SourceTree:
    """Modules under ``roots`` (top-level package name -> directory holding that package)."""

    def __init__(self, roots: dict[str, Path], reexports: dict[str, str] | None = None,
                 external: dict[str, dict[str, FieldInfo]] | None = None):
        self.roots = {k: Path(v) for k, v in roots.items()}
        # "trl.SFTConfig" -> "trl.trainer.sft_config": where a package's lazy __init__ re-exports a class from
        self.reexports = reexports or {}
        # "trl.SFTConfig" -> fields, for classes outside ``roots`` (read from the fixture)
        self.external = external or {}
        self._cache: dict[str, _Module | None] = {}

    # -- modules -------------------------------------------------------------------------------------------
    def _locate(self, module: str) -> tuple[Path, bool] | None:
        top = module.split(".")[0]
        root = self.roots.get(top)
        if root is None:
            return None
        base = root.joinpath(*module.split("."))
        if base.with_suffix(".py").is_file():
            return base.with_suffix(".py"), False
        if (base / "__init__.py").is_file():
            return base / "__init__.py", True
        return None

    def module(self, name: str) -> _Module | None:
        if name in self._cache:
            return self._cache[name]
        found = self._locate(name)
        if found is None:
            self._cache[name] = None
            return None
        path, is_pkg = found
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = str(path.relative_to(self.roots[name.split(".")[0]]))
        mod = _Module(name, rel, is_pkg, tree, {}, {}, {})
        package = name if is_pkg else name.rpartition(".")[0]
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                mod.classes[node.name] = node
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".")
                    base = ".".join(parts[: len(parts) - (node.level - 1)])
                    src = f"{base}.{node.module}" if node.module else base
                else:
                    src = node.module or ""
                for a in node.names:
                    mod.imports[a.asname or a.name] = (src, a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    mod.imports[a.asname or a.name.split(".")[0]] = (a.name, None)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                mod.aliases[node.targets[0].id] = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                mod.aliases[node.target.id] = node.value
            elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
                mod.aliases[node.name.id] = node.value
        self._cache[name] = mod
        return mod

    def _resolve_name(self, module: str, name: str, depth: int = 0) -> tuple[str, str] | None:
        """(defining module, name) of ``name`` as seen from ``module``, following imports and re-exports."""
        if depth > 20:
            return None
        mod = self.module(module)
        if mod is None:
            return None
        if name in mod.classes or name in mod.aliases:
            return module, name
        if name in mod.imports:
            src, attr = mod.imports[name]
            if attr is None:
                return None
            key = f"{src.split('.')[0]}.{attr}"
            if key in self.external and self.module(src) is None:
                return src, attr
            target = self.reexports.get(f"{src}.{attr}") or self.reexports.get(key)
            if target and self.module(target) is not None:
                return self._resolve_name(target, attr, depth + 1)
            if self.module(src) is not None:
                return self._resolve_name(src, attr, depth + 1)
            if self.module(f"{src}.{attr}") is not None:      # `from pkg import submodule`
                return None
            return src, attr
        return None

    # -- Literal choices -----------------------------------------------------------------------------------
    def _choices(self, module: str, ann: ast.expr, depth: int = 0) -> tuple | None:
        if depth > 10:
            return None
        if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):   # X | None
            sides = [s for s in (ann.left, ann.right) if not (isinstance(s, ast.Constant) and s.value is None)]
            if len(sides) == 1:
                return self._choices(module, sides[0], depth + 1)
            return None
        if isinstance(ann, ast.Subscript):
            head = ann.value
            hname = head.id if isinstance(head, ast.Name) else head.attr if isinstance(head, ast.Attribute) else ""
            if hname == "Literal":
                elts = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
                if all(isinstance(e, ast.Constant) for e in elts):
                    return tuple(e.value for e in elts)
                return None
            if hname == "Optional":
                return self._choices(module, ann.slice, depth + 1)
            return None
        if isinstance(ann, ast.Name):
            where = self._resolve_name(module, ann.id)
            if where is None:
                return None
            mod = self.module(where[0])
            if mod is not None and where[1] in mod.aliases:
                return self._choices(where[0], mod.aliases[where[1]], depth + 1)
        return None

    # -- fields --------------------------------------------------------------------------------------------
    def class_fields(self, module: str, name: str, depth: int = 0) -> dict[str, FieldInfo]:
        where = self._resolve_name(module, name)
        if where is None:
            raise KeyError(f"cannot resolve {name} from {module}")
        mod_name, cls_name = where
        ext_key = f"{mod_name.split('.')[0]}.{cls_name}"
        mod = self.module(mod_name)
        if mod is None or cls_name not in mod.classes:
            if ext_key in self.external:
                return dict(self.external[ext_key])
            raise KeyError(f"{ext_key}: not in the source roots and not in the external field table")
        cls = mod.classes[cls_name]
        out: dict[str, FieldInfo] = {}
        for base in reversed(cls.bases):              # MRO-ish: later bases first, earlier ones override
            bname = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
            if bname in (None, "object", "Generic", "Enum", "ABC") or depth > 30:
                continue
            try:
                out.update(self.class_fields(mod_name, bname, depth + 1))
            except KeyError:
                if bname in mod.imports and mod.imports[bname][0].split(".")[0] in ("typing", "enum", "abc"):
                    continue
                raise
        for node in cls.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if _is_classvar(node.annotation):
                    continue
                fname = node.target.id
                out[fname] = FieldInfo(
                    name=fname, owner=f"{mod_name}:{cls_name}", file=mod.file, line=node.lineno,
                    annotation=ast.unparse(node.annotation), init=_init_flag(node.value),
                    choices=self._choices(mod_name, node.annotation))
        return out

    def init_fields(self, module: str, name: str) -> dict[str, FieldInfo]:
        return {k: v for k, v in self.class_fields(module, name).items() if v.init and not k.startswith("_")}


def script_dataclasses(tree: SourceTree, script_module: str) -> list[str]:
    """Names passed to ``parse_script_args(...)`` in a training script."""
    mod = tree.module(script_module)
    if mod is None:
        raise FileNotFoundError(script_module)
    for node in ast.walk(mod.tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "parse_script_args":
            return [a.id for a in node.args if isinstance(a, ast.Name)]
    raise ValueError(f"{script_module}: no parse_script_args call")


def script_fields(tree: SourceTree, script_module: str) -> dict[str, FieldInfo]:
    """Every init field of every dataclass the script parses (first declarer wins on a shared name)."""
    out: dict[str, FieldInfo] = {}
    for cls in script_dataclasses(tree, script_module):
        for k, v in tree.init_fields(script_module, cls).items():
            out.setdefault(k, v)
    return out


def load_external(path: Path) -> dict[str, dict[str, FieldInfo]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for cls, fields in data["classes"].items():
        out[cls] = {k: FieldInfo(**{**v, "choices": tuple(v["choices"]) if v["choices"] is not None else None})
                    for k, v in fields.items()}
    return out


def dump_fields(fields: dict[str, FieldInfo]) -> dict[str, dict]:
    return {k: {**asdict(v), "choices": list(v.choices) if v.choices is not None else None}
            for k, v in sorted(fields.items())}
