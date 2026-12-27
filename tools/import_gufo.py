#!/usr/bin/env python3
"""Import the DeepSeek V4.1 engine and the expert store from a Gufo tree.

import_gufo.py GUFO_TREE

Copies src/models/deepseek41flash, src/runtime/hip/expert_stream and their
tools and tests over this repository's copies, renamed so that both this
extension and Gufo's built-in deepseek41flash link into one executable. It
overwrites local changes: run it on the `gufo-import` branch, commit, and merge
that branch (UPSTREAM.md).
"""

import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MODEL = "src/models/deepseek41flash"
STORE = "src/runtime/hip/expert_stream"
SOURCE_SUFFIXES = {".cpp", ".hpp", ".h", ".hip", ".inc", ".cmake", ".py", ".json"}

# Files with a role only inside the Gufo tree. The drivers need the GGUF reader
# Gufo opens for a file, which a model directory does not have.
SKIP = {
    "drivers.cpp",
    "extension.json",
    "library.json",
    "LICENSE.deepseek41flash",
    "UPSTREAM.md",
    "tests/openai_chat_test.cpp",
    "tests/uncounted_allocations.json",
}
SKIP_DIRS = {"functional", "__pycache__"}

# Private headers and the public ones that forward them.
HEADERS = {
    "src/ext/host_budget.hpp": "gufo/ext/host_budget.hpp",
    "src/platform/os/fs.hpp": "gufo/ext/platform/fs.hpp",
    "src/platform/os/mapped_file.hpp": "gufo/ext/platform/mapped_file.hpp",
    "src/platform/os/os_info.hpp": "gufo/ext/platform/os_info.hpp",
    "src/platform/os/pages.hpp": "gufo/ext/platform/pages.hpp",
    "src/runtime/cache/expert_cache.hpp": "gufo/ext/text.hpp",
    "src/runtime/hip/address_space.hpp": "gufo/ext/experimental/state_memory.hpp",
    "src/runtime/hip/admission_query.hpp": "gufo/ext/experimental/admission_query.hpp",
    "src/runtime/hip/managed_alloc.hpp": "gufo/ext/experimental/managed_alloc.hpp",
    "src/runtime/hip/remap_barrier_device.hpp": "gufo/ext/experimental/state_memory.hpp",
    "src/runtime/logging/logging.hpp": "gufo/ext/host.hpp",
    "src/runtime/mem/ledger.hpp": "gufo/ext/experimental/state_memory.hpp",
    "src/runtime/mem/releasable.hpp": "gufo/ext/experimental/state_memory.hpp",
    "src/runtime/mem/remap_barrier.hpp": "gufo/ext/experimental/state_memory.hpp",
}
# The host's residency decision is shared process state, not store code.
RESIDENCY = r"(?:DecideResidency|DescribeResidency|Residency|SmallHeapFreeBytes)\b"


def convert(text: str) -> str:
    def include(match: re.Match) -> str:
        path = match[1]
        if path in HEADERS:
            return f"#include <{HEADERS[path]}>"
        if path.startswith((STORE + "/", "src/platform/os/async_reader")):
            return f'#include "store/{path.rsplit("/", 1)[1]}"'
        return match[0]

    text = re.sub(r'#include "([^"]+)"', include, text)
    text = text.replace(
        "#include <gufo/ext/experimental/expert_stream.hpp>",
        "#include <gufo/ext/experimental/expert_stream.hpp>\n\n"
        '#include "store/store.hpp"\n#include "store/store_setup.hpp"\n',
    )
    lines = []
    for line in text.split("\n"):
        # Includes a file gained twice, and `ds41_` in file names, stay as is.
        if line.startswith("#include"):
            line = line.replace("generated/deepseek41flash_", "generated/deepseek41multidrive_")
            if line.startswith("#include <gufo/") and line in lines:
                continue
            lines.append(line)
            continue
        line = re.sub(rf"\b(gufo::)?expert_stream::(?!{RESIDENCY})", r"\1md41_store::", line)
        line = re.sub(r"\bnamespace gufo::expert_stream\b", "namespace gufo::md41_store", line)
        line = re.sub(r"\bplatform::(Async\w+)", r"\1", line)
        line = re.sub(r"\bds41_(?!\w*(?:\.\w+)*\.(?:h|hpp|hip|cpp|inc)\b)", "md41_", line)
        line = line.replace("deepseek_v41_flash", "deepseek41_multidrive")
        line = line.replace("DS41_MODEL_SHAPE_NAME", "MD41_MODEL_SHAPE_NAME")
        line = line.replace("tools/models/deepseek41flash", "tools/ds41")
        line = line.replace("licenses/xolotl", "LICENSES/xolotl")
        line = line.replace("deepseek41flash", "deepseek41multidrive")
        line = re.sub(r"\bbridge_kernel\b", "md41_bridge_kernel", line)
        line = re.sub(r"\bmul_mat_vec_q_switch_type\b", "md41_mul_mat_vec_q_switch_type", line)
        lines.append(line)
    text = "\n".join(lines)
    host = "#include <gufo/ext/experimental/expert_stream.hpp>"
    if re.search(rf"expert_stream::{RESIDENCY}", text) and host not in text:
        text = text.replace("#include <gufo/", f"{host}\n#include <gufo/", 1)
    return text


def convert_reader(text: str) -> str:
    """The io_uring reader moves from gufo::platform into the store."""
    text = text.replace("namespace gufo::platform", "namespace gufo::md41_store")
    return re.sub(r"\b(?<!::)(PlatformFile|kInvalidFile)\b", r"platform::\1", text)


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix in SOURCE_SUFFIXES and "fixtures" not in source.parts:
        text = source.read_text()
        if source.name.startswith("async_reader"):
            text = convert_reader(text)
        elif source.suffix == ".py":
            # tools/models/deepseek41flash/x.py becomes tools/ds41/x.py.
            text = text.replace("parents[2]", "parents[1]").replace(
                "parents[3]", "parents[2]").replace(
                "tools/models/deepseek41flash", "tools/ds41")
            target.write_text(text)
            shutil.copymode(source, target)
            return
        target.write_text(convert(text))
        shutil.copymode(source, target)
    else:
        shutil.copy2(source, target)


def copy_tree(source: Path, target: Path) -> None:
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if path.is_dir() or SKIP_DIRS & set(relative.parts):
            continue
        if relative.as_posix() not in SKIP:
            copy(path, target / relative)


def main() -> None:
    gufo = Path(sys.argv[1]).resolve()
    model = gufo / MODEL
    if not model.is_dir():
        sys.exit(f"{gufo} has no {MODEL}")
    # Drop files Gufo no longer has.
    for name in ("kernels", "runtime", "store", "tests", "vision", "tools/probe"):
        shutil.rmtree(HERE / name, ignore_errors=True)
    copy_tree(model, HERE)
    for path in sorted((gufo / STORE).iterdir()):
        if not path.name.startswith("residency."):
            copy(path, HERE / "store" / path.name)
    for path in sorted((gufo / "src/platform/os").glob("async_reader*")):
        if "windows" not in path.name:
            copy(path, HERE / "store" / path.name)
    copy(gufo / "tests/runtime/hip/expert_stream_test.cpp",
         HERE / "tests/expert_stream_test.cpp")
    for name in ("model_path.hpp", "parallel_for.hpp", "source_path.hpp"):
        copy(gufo / "tests/support" / name, HERE / "tests/support" / name)
    copy_tree(gufo / "tools/models/deepseek41flash", HERE / "tools/ds41")
    shutil.copy2(gufo / "tools/gufo/gguf.py", HERE / "tools/gufo/gguf.py")


if __name__ == "__main__":
    main()
