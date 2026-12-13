"""Shows the code behind a figure or a computation, so that the entries are reproducible.

show(f, g, ...) prints, as Markdown, the source of each function with the helper
functions of its module that it uses (in the order they must be defined), and
the import lines of the module. The entries call it inside a collapsed callout.
"""
import inspect


def _module_functions(mod):
    """The functions of the module, looking through decorators such as functools.lru_cache."""
    found = {}
    for n, f in vars(mod).items():
        g = inspect.unwrap(f) if callable(f) else f
        if inspect.isfunction(g) and g.__module__ == mod.__name__:
            found[n] = f
    return found


def _dependencies(fn, mod_funcs, seen):
    """Helper functions of the module used by fn, the deepest first."""
    for name in inspect.unwrap(fn).__code__.co_names:
        helper = mod_funcs.get(name)
        if helper is not None and name not in seen:
            seen.add(name)
            yield from _dependencies(helper, mod_funcs, seen)
            yield name


def _imports(mod):
    lines = []
    for line in inspect.getsource(mod).splitlines():
        if line.startswith(("import ", "from ")):
            lines.append(line.replace("from .", "from wavelib."))
    return "\n".join(lines)


def _constants(fn, mod, mod_funcs):
    """Module-level constants used by fn or its helpers, written as assignments."""
    import pathlib
    names = set(inspect.unwrap(fn).__code__.co_names)
    for helper in mod_funcs.values():
        names |= set(inspect.unwrap(helper).__code__.co_names)
    lines = []
    for name in sorted(names):
        if name in mod_funcs or not hasattr(mod, name):
            continue
        value = getattr(mod, name)
        if isinstance(value, pathlib.PurePath):
            lines.append(f"{name} = Path({str(value)!r})")
        elif isinstance(value, (int, float, str, bool, tuple, list, dict)):
            lines.append(f"{name} = {value!r}")
    return lines


def show(*fns, extra=""):
    """Prints ONE code block with everything the listed functions need (imports, constants,
    helpers, each function once), followed by `extra` (code written by the entry)."""
    heads, consts, bodies, seen_names = [], [], [], set()
    for fn in fns:
        mod = inspect.getmodule(inspect.unwrap(fn))
        mod_funcs = _module_functions(mod)
        seen = {fn.__name__}
        names = list(_dependencies(fn, mod_funcs, seen)) + [fn.__name__]
        for n in names:
            if n not in seen_names:
                seen_names.add(n)
                bodies.append(inspect.getsource(inspect.unwrap(mod_funcs[n])).rstrip())
        for line in _constants(fn, mod, mod_funcs):
            if line not in consts:
                consts.append(line)
        for line in _imports(mod).splitlines():
            if line not in heads:
                heads.append(line)
    if any("Path(" in c for c in consts) and "from pathlib import Path" not in heads:
        heads.insert(0, "from pathlib import Path")
    parts = ["\n".join(heads), "\n".join(consts), "\n\n".join(bodies), extra.strip("\n")]
    text = "\n\n".join(p for p in parts if p.strip())
    print("```python\n" + text + "\n```")


def ojs_listing(qmd_path, fig_id):
    """The source of the OJS cell of a figure, as a code block, read from the entry itself.

    The entry has the live cell (with its code hidden), and the listing is printed inside the
    same collapsible as the Python code, so that each figure has one "Code" block.
    """
    import re
    text = open(qmd_path, encoding="utf-8").read()
    i = text.index("::: {#" + fig_id + "}")
    j = text.index("```{ojs}", i)
    k = text.index("\n```", j + 8)
    body = text[j + len("```{ojs}"):k].split("\n")
    body = [line for line in body if not line.startswith("//| ")]
    code = "\n".join(body).strip("\n")
    return "```javascript\n" + code + "\n```"
