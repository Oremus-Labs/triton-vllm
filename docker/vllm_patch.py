#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, FrozenSet, List, Set, Tuple, Union, Callable, get_args, get_origin


try:
    from types import UnionType as _BuiltinUnionType
except ImportError:  # pragma: no cover
    _BuiltinUnionType = None


HELPER_SNIPPET = dedent(
    """
try:
    from types import UnionType as _BuiltinUnionType
except ImportError:  # pragma: no cover
    _BuiltinUnionType = None

_GENERIC_ALIAS_TO_TYPING = {
    list: List,
    tuple: Tuple,
    dict: Dict,
    set: Set,
    frozenset: FrozenSet,
}


def _canonicalize_generic_alias(annotation: Any) -> Any:
    if _BuiltinUnionType is not None and isinstance(annotation, _BuiltinUnionType):
        args = tuple(_canonicalize_generic_alias(arg) for arg in annotation.__args__)
        return Union[args]

    origin = get_origin(annotation)
    if origin is None:
        return annotation
    if _BuiltinUnionType is not None and origin is _BuiltinUnionType:
        args = tuple(_canonicalize_generic_alias(arg) for arg in get_args(annotation))
        return Union[args]
    if origin is Union:
        args = tuple(_canonicalize_generic_alias(arg) for arg in get_args(annotation))
        return Union[args]
    typing_alias = _GENERIC_ALIAS_TO_TYPING.get(origin)
    if typing_alias is None:
        return annotation
    args = tuple(_canonicalize_generic_alias(arg) for arg in get_args(annotation))
    if typing_alias in (List, Set, FrozenSet):
        param = args[0] if args else Any
        return typing_alias[param]
    if typing_alias is Dict:
        key = args[0] if args else Any
        value = args[1] if len(args) > 1 else Any
        return typing_alias[key, value]
    if typing_alias is Tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return typing_alias[args[0], ...]
        return typing_alias[args]
    return annotation


def _normalize_schema_annotations(op_func: Callable) -> Callable:
    annotations = getattr(op_func, "__annotations__", None)
    if not annotations:
        return op_func
    normalized = {}
    changed = False
    for key, annotation in annotations.items():
        normalized_annotation = _canonicalize_generic_alias(annotation)
        normalized[key] = normalized_annotation
        if normalized_annotation is not annotation:
            changed = True
    if changed:
        op_func.__annotations__ = normalized
    return op_func
"""
).strip()


def resolve_pkg_root(base: Path) -> Path:
    if (base / "distributed").exists():
        return base
    if (base / "vllm").exists():
        return base / "vllm"
    raise FileNotFoundError(f"Failed to locate vLLM package root below {base}")


def ensure_typing_import(text: str, symbol: str) -> str:
    target = f"from typing import {symbol}"
    if target in text:
        return text
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if not line.startswith("from typing import"):
            continue
        if symbol in {part.strip() for part in line.split("import", 1)[1].split(",")}:
            return text
        lines[idx] = line + f", {symbol}"
        return "\n".join(lines)

    insert_idx = 0
    for idx, line in enumerate(lines):
        if line.startswith("from __future__ import"):
            insert_idx = idx + 1
    lines.insert(insert_idx, target)
    return "\n".join(lines)


def patch_parallel_state(root: Path) -> None:
    path = root / "distributed" / "parallel_state.py"
    if not path.exists():
        return
    text = path.read_text()
    if "Optional, List" not in text:
        text = text.replace("from typing import Any, Optional", "from typing import Any, Optional, List", 1)
    text = text.replace("output_shape: list[int]", "output_shape: List[int]")
    path.write_text(text)


def patch_torch_utils(root: Path) -> None:
    path = root / "utils" / "torch_utils.py"
    if not path.exists():
        return
    text = path.read_text()
    import_line = "from typing import TYPE_CHECKING, Any, TypeVar"
    expanded_import = (
        "from typing import TYPE_CHECKING, Any, TypeVar, Dict, FrozenSet, "
        "List, Set, Tuple, Union, get_args, get_origin"
    )
    if import_line in text and expanded_import not in text:
        text = text.replace(import_line, expanded_import, 1)
    if "def _normalize_schema_annotations" not in text:
        marker = "T = TypeVar"
        idx = text.find(marker)
        if idx == -1:
            raise RuntimeError(f"Failed to locate '{marker}' in torch_utils.py")
        text = text[:idx] + HELPER_SNIPPET + "\n\n\n" + text[idx:]
    marker = '    if hasattr(torch.library, "infer_schema"):'
    hook = "    op_func = _normalize_schema_annotations(op_func)"
    if hook not in text and marker in text:
        text = text.replace(marker, hook + "\n" + marker, 1)
    path.write_text(text)


def patch_fp8_utils(root: Path) -> None:
    path = root / "model_executor" / "layers" / "quantization" / "utils" / "fp8_utils.py"
    if not path.exists():
        return
    text = path.read_text()
    if "List" not in text.splitlines():
        text = text.replace("from typing import Any", "from typing import Any, List", 1)
    text = text.replace("list[int]", "List[int]")
    path.write_text(text)


def patch_lora_ops(root: Path) -> None:
    triton_dir = root / "lora" / "ops" / "triton_ops"
    if not triton_dir.exists():
        return

    def ensure_list_import(text: str) -> str:
        if "from typing import List" in text:
            return text
        lines = text.splitlines()
        for idx, line in enumerate(lines):
            if line.startswith("from typing import"):
                if "List" in line:
                    return "\n".join(lines)
                lines[idx] = line + ", List"
                return "\n".join(lines)
        for idx, line in enumerate(lines):
            if line.startswith("import torch"):
                lines.insert(idx, "from typing import List")
                return "\n".join(lines)
        lines.insert(0, "from typing import List")
        return "\n".join(lines)

    for path in triton_dir.glob("*.py"):
        text = path.read_text()
        if "list[" not in text:
            continue
        text = ensure_list_import(text)
        text = text.replace("list[", "List[")
        path.write_text(text)


def patch_custom_op_generics(root: Path) -> None:
    for path in root.rglob("*.py"):
        if not path.is_file():
            continue
        text = path.read_text()
        if "direct_register_custom_op" not in text:
            continue
        if "list[" not in text:
            continue
        text = text.replace("list[", "List[")
        text = ensure_typing_import(text, "List")
        path.write_text(text)


def patch_flashinfer_defaults(root: Path) -> None:
    path = (
        root
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "flashinfer_trtllm_moe.py"
    )
    if not path.exists():
        return
    text = path.read_text()
    target = "routing_method_type: int = RoutingMethodType.DeepSeekV3"
    replacement = (
        "routing_method_type: int = int(RoutingMethodType.DeepSeekV3)"
    )
    if target in text:
        text = text.replace(target, replacement, 1)
        path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", help="Path to vLLM package to patch")
    parser.add_argument(
        "--installed",
        action="store_true",
        help="Patch installed vLLM package (overrides --root)",
    )
    args = parser.parse_args()

    if args.installed:
        import vllm  # type: ignore

        root = Path(vllm.__file__).resolve().parent
    elif args.root:
        root = Path(args.root).resolve()
    else:
        raise SystemExit("Must specify --root or --installed")

    pkg_root = resolve_pkg_root(root)

    patch_parallel_state(pkg_root)
    patch_torch_utils(pkg_root)
    patch_fp8_utils(pkg_root)
    patch_lora_ops(pkg_root)
    patch_custom_op_generics(pkg_root)
    patch_flashinfer_defaults(pkg_root)


if __name__ == "__main__":
    main()
