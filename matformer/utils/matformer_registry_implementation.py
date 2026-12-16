import ast
import configparser
import importlib
import importlib.util
import inspect
import os
import re
import sys
from collections import defaultdict
from functools import total_ordering
from pathlib import Path
from typing import Any, Optional
from matformer.utils import env_variables, preferences
import traceback


class RegistryError(Exception):
    """Base class of every error raised by the registry itself."""


class ImplementationNotAvailable(RegistryError):
    """An implementation cannot run on this system (missing dependency, broken import or failed _test())."""


class ImplementationInitError(RegistryError):
    """The implementation was selected, but its constructor raised.
    The original exception (with its original traceback) is preserved as __cause__, so the
    traceback the user reads always starts inside their own implementation, not in the registry."""


class NoImplementationAvailable(RegistryError):
    """Every candidate implementation of a variant failed or was filtered out."""


def _keep_class(cls):
    """The registry decorators are pure annotations: the registration itself is done by the AST
    scan of the package, so at import time they must leave the class untouched."""
    return cls


def _parse_constraints(constraints: Any) -> dict:
    if not constraints:
        return {}
    if isinstance(constraints, str):
        return {constraints: True}
    if isinstance(constraints, dict):
        return {str(k): bool(v) for k, v in constraints.items()}
    return {str(k): True for k in constraints}


@total_ordering
class RegisteredImplementation:
    """
    This class represents a single implementation, ex. a kernel for a neural network operator (plain pyTorch, liger, transformer-engine, custom kernels...)
    Each implementation has a priority, defined with the decorator's call (see module-docs for details) and RegisteredImplementation istances
    can be ordered by priority, as they implement ordering operators __eq__ and __lt__
    get_implementation returns the package, if it's available, or None if any error occurr (ex, an ImportError);
    instantiate runs the availability _test() of the class (see MatformerRegistry.run_implementation_test),
    builds the object and raises a RegistryError explaining why it cannot be used here, if that's the case.
    """
    def __init__(self, implementation_name: str, pkgname: str, registry: "MatformerRegistry",
                 _kwargs: dict, category: Optional[str] = None, variant: Optional[str] = None):
        self.implementation_name = implementation_name
        self.pkgname = pkgname
        self.registry = registry
        self.category = category # Set by the owning RegisteredVariant, only used for readable messages
        self.variant = variant
        self.priority = int(_kwargs.get('priority', 0))
        self.metadata = _kwargs.get('metadata', {})
        self.requires = _kwargs.get('requires', [])
        self.params_names = _kwargs.get('params_names', {})
        self.constraints = _parse_constraints(_kwargs.get('constraints', None))

    def __eq__(self, other):
        if not isinstance(other, RegisteredImplementation):
            return NotImplemented
        return self.priority == other.priority
    def __lt__(self, other):
        if not isinstance(other, RegisteredImplementation):
            return NotImplemented
        return self.priority < other.priority

    def __repr__(self):
        return f"{self.describe()}"

    def describe(self) -> str:
        """Human-readable identification of this implementation, used in warnings and errors."""
        where = f"{self.category}.{self.variant}" if self.category else "the registry"
        location = self.registry._get_filepath(self.pkgname, relative=True)
        at = f", {location}" if location else ""
        return f"implementation '{self.implementation_name}' of {where} (class {self.pkgname}{at})"

    def get_implementation(self):
        return self.registry.import_package(self.pkgname)  

    @staticmethod
    def _failure_origin(error: BaseException) -> str:
        """Where the constructor actually broke, so the summary line points at the user's code
        instead of leaving only the bare exception text."""
        tb = error.__traceback__
        if tb is None:
            return ""
        frame = traceback.extract_tb(tb)[-1]
        line = (frame.line or "").strip()
        source = f": {line}" if line else ""
        return f"\n    at {frame.filename}:{frame.lineno}, in {frame.name}{source}"

    def instantiate(self, **kwargs):
        package = self.get_implementation()
        if package is None:
            raise ImplementationNotAvailable(f"{self.describe()} could not be imported")
        self.registry.run_implementation_test(self)
        self.registry.run_config_test(self, package, kwargs)
        # Attaching metadata and params_names to the instantiated object. This may be changed/deprecated in future
        try:
            obj = package(**kwargs)
        except Exception as e:
            raise ImplementationInitError(
                f"{self.describe()} raised {type(e).__name__} while being constructed: {e}"
                f"{self._failure_origin(e)}"
            ) from e
        obj._matformer_metadata = self.metadata
        try:
            obj._matformer_category = self.category
            obj._matformer_variant = self.variant
            obj._matformer_implementation = self.implementation_name
        except (AttributeError, TypeError):
            pass
        # A class may declare its own stable parameter names; the registry's mapping (from the
        # `params_names` of the decorator) refines them name by name, so a class declares once what
        # every implementation of it shares, and an implementation overrides only what differs.
        obj._params_names = {**getattr(type(obj), "_params_names", {}), **self.params_names}
        inner = getattr(obj, "inner", None)
        if inner is not None and "transparent" in str(getattr(type(obj), "__annotations__", {}).get("inner", "")):
            if getattr(inner, "_matformer_category", None) is None:
                try:
                    inner._matformer_category = self.category
                    inner._matformer_variant = self.variant
                    inner._matformer_implementation = self.implementation_name
                except (AttributeError, TypeError):
                    pass
        return obj


class RegisteredCommands:
    """One MatformerCommands group registered via @registry.register_commands(namespace)."""

    def __init__(self, namespace: str, pkgname: str, registry: "MatformerRegistry", _kwargs: dict):
        self.namespace = namespace
        self.pkgname = pkgname
        self.registry = registry
        self.description = _kwargs.get("description", "")
        self.expose_meta = bool(_kwargs.get("expose_meta", False))
        self.server_only = bool(_kwargs.get("server_only", False))
        self.metadata = _kwargs


class RegisteredVariant:
    """
    This class represents a variant, ex "cross_entropy_loss" for the category "loss".
    A variant can optionally have a "definition", that is, its own dataclass compatible with the
    MatformerConfig's logic. 
    A variant can have none, one or more implementations. In case more than one implementations are present,
    the preferred one is resolved through a priority decision (more info in module-level docs)
    """
    def __init__(self, category: str, registry: "MatformerRegistry", name: Optional[str] = None):
        self.name=name # The variant's name              
        self.category=category #The category to which this variant belongs
        self.registry=registry
        self.implementations=dict()
        self.definition=None # This stores the pkgname of the variant's dataclass
        self.documentation=None # Optional dict: {pkgname, short_description, docstring}

    def register_definition(self, pkgname: str):
        if self.definition is not None:
            print(f"WARNING: variant {self.name} (category {self.category}) already has a definition ({self.definition}); overwriting with {pkgname}.")
        self.definition=pkgname
    def register_documentation(self, pkgname: str, short_description: str = "", docstring: str = ""):
        if self.documentation is not None:
            print(f"WARNING: variant {self.name} (category {self.category}) already has documentation ({self.documentation['pkgname']}); overwriting with {pkgname}.")
        self.documentation = {
            "pkgname": pkgname,
            "short_description": short_description,
            "docstring": docstring,
        }
    def register_implementation(self, implementation_name: str, pkgname: str, _kwargs: dict):
        self.implementations[implementation_name]=RegisteredImplementation(
            implementation_name=implementation_name, pkgname=pkgname, registry=self.registry, _kwargs=_kwargs,
            category=self.category, variant=self.name)
    def get_instance(self, preferred: Optional[str] = None, constraints: Optional[Any] = None, **kwargs):
        """
        Implementation priority: 
        1. implementation directly asked for with the parameter "preferred" (ex. 'torch')
        2. os environment variable MATFORMER_<CATEGORY>_<VARIANT> (ex. MATFORMER_ATTENTION_NORMAL=sdpa)
        3. priority queue, skipping implementations whose `requires` packages are unimportable,
           whose _test() failed (see MatformerRegistry.run_implementation_test) or that don't
           support the active constraints

        A candidate that fails never ends the search: it is just recorded, and the next one is
        tried. Only when every candidate failed NoImplementationAvailable is raised, listing the
        reason of each attempt (the last construction error, if any, is chained as __cause__).
        """
        active_constraints = self.registry.active_constraints(constraints)
        attempts = []            # [(implementation name, reason of the failure)]
        attempted = set()
        last_error: Optional[Exception] = None

        def try_implementation(impl: RegisteredImplementation, source: str):
            nonlocal last_error
            attempted.add(impl.implementation_name)
            reason = self.registry.implementation_unavailable_reason(impl)
            if reason is None:
                reason = self.registry.constraints_unavailable_reason(impl, active_constraints)
            if reason is not None:
                attempts.append((impl.implementation_name, reason))
                return None
            try:
                instance = impl.instantiate(**kwargs)
            except RegistryError as error:
                last_error = error
                attempts.append((impl.implementation_name, str(error)))
                return None
            if env_variables.registry_verbose:
                self.registry.announce(self.category, self.name, impl.implementation_name, source, active_constraints)
            return instance

        if len(self.implementations)==0:
            raise NoImplementationAvailable(f"Variant {self.name} (category {self.category}) doesn't have any registered implementation.")
        #1. Preferred parameter
        if preferred is not None:
            if preferred not in self.implementations:
                print(f"WARNING: preferred implementation '{preferred}' is not registered for "
                      f"{self.category}.{self.name}. Available implementations: {list(self.implementations)}")
            else:
                result = try_implementation(self.implementations[preferred], 'preferred')
                if result is not None:
                    return result
                print(f"WARNING: preferred implementation {preferred} is not available for "
                      f"{self.category}.{self.name}; falling back to the priority queue.")
        #2. Environment variable
        env_key = f"MATFORMER_{self.category.upper()}_{self.name.upper()}"
        env_preferred = os.environ.get(env_key)
        if env_preferred and env_preferred not in attempted: # "attempted": already tried as preferred
            if env_preferred in self.implementations:
                result = try_implementation(self.implementations[env_preferred], env_key)
                if result is not None:
                    return result
                print(f"WARNING: environment-selected implementation '{env_preferred}' failed; falling back to the priority queue.")
            else:
                print(f"WARNING: {env_key}='{env_preferred}' is not a registered implementation for "
                      f"{self.category}.{self.name}. Available implementations: {list(self.implementations)}")
        #3. registry.ini override (machine-local default)
        ini_preferred = self.registry.ini_preferred(self.category, self.name)
        if ini_preferred and ini_preferred not in attempted:
            if ini_preferred in self.implementations:
                result = try_implementation(self.implementations[ini_preferred], 'registry.ini')
                if result is not None:
                    return result
                print(f"WARNING: registry.ini implementation '{ini_preferred}' failed for "
                      f"{self.category}.{self.name}; falling back to the priority queue.")
            else:
                print(f"WARNING: registry.ini sets {self.category}.{self.name}='{ini_preferred}' which is not registered. "
                      f"Available implementations: {list(self.implementations)}")
        #4. Priority queue
        for impl in sorted(self.implementations.values(), key=lambda i: (-i.priority, i.implementation_name)): #From highest priority to lowest
            if impl.implementation_name in attempted: # Already tried (preferred or env var), don't report it twice
                continue
            result = try_implementation(impl, 'priority queue')
            if result is not None:
                return result
        # X. Everything failed :(
        details = "\n".join(
            f"  - {name}: {str(reason).replace(chr(10), chr(10) + '    ')}" for name, reason in attempts
        ) or "  (no implementation was eligible)"
        constraint_note = f" (active constraints: {sorted(active_constraints)})" if active_constraints else ""
        raise NoImplementationAvailable(
            f"All the implementations of variant '{self.name}' category '{self.category}' failed{constraint_note}.\n"
            f"Attempted implementations:\n{details}"
        ) from last_error

    def get_definition(self):
        if not self.definition:
            print(f"Variant {self.name} doesn't have an associated dataclass.")
            return None
        cls = self.registry.import_package(self.definition)
        if cls is not None: # Stamped so that a config knows which category/variant it belongs to
            cls._matformer_category = self.category
            cls._matformer_variant = self.name
        return cls

class RegisteredGuiPanel:
    """Declarative GUI panel registered by a plugin or external research module.

    Discovered lazily via ``@registry.register_gui_panel(...)`` during AST scan (or added
    dynamically with ``registry.add_gui_panel(...)``). Holds zero toolkit references: only
    metadata plus a TOML path or inline TOML string parsed on demand by the server/GUI core.
    """

    def __init__(self, panel_id: str, pkgname: str, registry: "MatformerRegistry",
                 _kwargs: dict, source_file: Optional[Path] = None):
        self.panel_id = str(panel_id)
        self.pkgname = pkgname
        self.registry = registry
        self.title = str(_kwargs.get("title") or panel_id.replace("_", " ").title())
        self.slot = str(_kwargs.get("slot") or "task_inspector")
        self.plugin_kind = _kwargs.get("plugin_kind")
        self.when = str(_kwargs.get("when") or "mounted")
        self.order = int(_kwargs.get("order", 50))
        self.description = str(_kwargs.get("description") or "")
        self.metadata = dict(_kwargs.get("metadata") or {})
        self.toml_str = _kwargs.get("toml_str")
        raw_toml = _kwargs.get("toml")
        self.toml_path: Optional[Path] = None
        if raw_toml:
            p = Path(str(raw_toml)).expanduser()
            if not p.is_absolute() and source_file is not None:
                p = Path(source_file).resolve().parent / p
            self.toml_path = p
        self.source_file = Path(source_file).resolve() if source_file is not None else None


class RegisteredCategory:
    """
    This class stores information about a specific category, the top-level hierarchy of the register.

    """
    def __init__(self, registry: "MatformerRegistry", name: str):
        self.name=name
        self.registry=registry
        self.variants = defaultdict(lambda: RegisteredVariant(category=self.name, registry=registry))
        self.default_variant=None
        self.has_definition=False
        self.is_multi=None
    def register_definition(self, variant: str, pkgname: str, default: bool = False, is_multi: bool = False):
        if self.is_multi is None:
            self.is_multi=is_multi
        else:
            assert is_multi == self.is_multi,f"Error: be sure that all the dataclasses definitions for the category {self.name} are of the same type (MatformerConfig OR MatformerMultiConfig)"
        self.variants[variant].name = variant
        self.variants[variant].register_definition(pkgname)
        if default:
            if self.default_variant is not None:
                print(f"Warning: you've set more than one default variant for category {self.name}. Variant {variant} is overriding {self.default_variant} as default for this category.")
            self.default_variant=variant
        self.has_definition=True
    def register_implementation(self, variant: str, implementation: str, pkgname: str, _kwargs: dict):
        self.variants[variant].name = variant 
        self.variants[variant].register_implementation(implementation_name=implementation, pkgname=pkgname, _kwargs=_kwargs)
    def register_documentation(self, variant: str, pkgname: str, short_description: str = "", docstring: str = ""):
        self.variants[variant].name = variant
        self.variants[variant].register_documentation(pkgname=pkgname, short_description=short_description, docstring=docstring)
    def get_definition(self, variant: Optional[str] = None):
        if variant is None:
            assert self.default_variant is not None,f"FATAL: Category {self.name} doesn't have a default variant. Please specify the desired variant. Available variiants: {self.variants}"
            variant=self.default_variant
        if variant not in self.variants.keys():
            raise ValueError(f"Category {self.name} doesn't have variant {variant}. Available variants: {self.variants.keys()}")
        return self.variants[variant].get_definition()
    def get_instance(self, variant: str, preferred: Optional[str] = None, constraints: Optional[Any] = None, **kwargs):
        if variant not in self.variants.keys():
            raise ValueError(f"Category {self.name} doesn't have variant {variant}. Available variants: {self.variants.keys()}")
        return self.variants[variant].get_instance(preferred=preferred, constraints=constraints, **kwargs)


class MatformerRegistry:
    def __init__(self):
        reg_path = Path(__file__)
        if reg_path.parent.name!='utils':
            print(f"WARNING: it seems that the {reg_path.name} file, which implements the registry, is not in the 'utils' folder. Execution will continue, but correctness is not guaranteed.")
        self.root_path=reg_path.parent.parent
        self.root_modname=self.root_path.name
        self.modname_filepath={} #k=module's dotted path (modname), v=python file path
        self.pkgname_modname={} #k=pkgname v=modname
        self.register_types=['register', 'register_dataclass', 'register_commands', 'register_gui_panel', 'register_documentation'] #The decorators for which the registration will be invoked
        self.allowed_register_kwargs={'priority','metadata','requires','params_names','constraints','default'}
        self.allowed_commands_kwargs={'description','expose_meta','server_only','metadata'}
        self.allowed_gui_panel_kwargs={'title','slot','toml','toml_str','plugin_kind','when','order','description','metadata'}
        self.registry = defaultdict(lambda: RegisteredCategory(registry=self, name=None))
        self.commands: dict[str, RegisteredCommands] = {}
        self.gui_panels: dict[str, RegisteredGuiPanel] = {}
        self.allow_overwrite=True #
        self.default_constraints={} # Constraint names active for every create() call (see set_default_constraints)
        # The internal cache of imported modules and packages
        self.imported_modules={}
        self.failed_modules=[]
        self.imported_packages={}
        self.failed_packages=[]
        self.importable_packages={} # k=requirement name (ex. 'flash_attn'), v=bool: is it importable here?
        # Global outcome of the _test() of the implementations: k=pkgname, v=None if the test passed,
        # error message if it failed. A test is never run twice in the same process, so a whole model
        # pays the cost of (ex.) the flash-attention smoke test only once.
        self.test_results={}
        self.announced=set() # (category, variant, implementation, source, constraints) already reported, to avoid printing the same line for every layer
        # To reconstruct the inheritance graph
        self.class_bases={}
        self.class_lines={}          # class name -> (lineno, end_lineno)
        self.class_module={}         # class name -> modname, so a class can be re-read from source
        # Per-module views used to read a class' fields from source (ast_dataclass_fields):
        # what each module defines and what each import alias points to.
        self.module_defined={}       # modname -> set of class names defined in the module
        self.module_imports={}       # modname -> {imported name: source modname}
        self._ast_trees={}           # modname -> (lines, tree), parsed on demand
        # Modules living outside the package (MATFORMER_ASSETS/extra_plugins): they are loaded by
        # file path instead of by dotted name. See walk_asset_plugins().
        self.external_modules=set()
        self.ini_path = Path(os.environ.get("MATFORMER_REGISTRY_INI") or preferences.path("registry"))
        self.ini_overrides: dict[tuple[str, str], str] = {}

    # (mostly) internal functions
    def populate_registry(self):
        """
        Scans all the py files in matformer's root, plus the user's extra_plugins folder when
        MATFORMER_ASSETS is configured, and populate the registry
        """
        self.walk_py_files()
        self.walk_asset_plugins()
        self.ast_scan()
        self.load_ini()

    def load_ini(self, path: Optional[Path] = None) -> dict[tuple[str, str], str]:
        """Load optional machine-local implementation overrides from `registry.ini`."""
        target = Path(path) if path is not None else self.ini_path
        self.ini_overrides = {}
        if not target.is_file():
            return self.ini_overrides
        parser = configparser.ConfigParser()
        parser.optionxform = str  # preserve variant casing
        try:
            parser.read(target, encoding="utf-8")
        except Exception as e:
            print(f"WARNING: could not parse {target}: {e}")
            return self.ini_overrides
        for section in parser.sections():
            for variant, impl in parser.items(section):
                impl = impl.strip()
                if impl and impl.lower() != "auto":
                    self.ini_overrides[(section.strip(), variant.strip())] = impl
        return self.ini_overrides

    def save_ini(self, overrides: Optional[dict[tuple[str, str], str]] = None, path: Optional[Path] = None) -> Path:
        """Persist implementation overrides to `registry.ini` and update live state."""
        target = Path(path) if path is not None else self.ini_path
        data = self.ini_overrides if overrides is None else {
            (c, v): str(i).strip() for (c, v), i in overrides.items() if i and str(i).strip().lower() != "auto"
        }
        parser = configparser.ConfigParser()
        parser.optionxform = str
        for (cat, var), impl in sorted(data.items()):
            if not parser.has_section(cat):
                parser.add_section(cat)
            parser.set(cat, var, impl)
        with target.open("w", encoding="utf-8") as f:
            f.write("# Matformer machine-local registry overrides (edit via ./configure)\n")
            parser.write(f)
        self.ini_overrides = dict(data)
        return target

    def ini_preferred(self, category: str, variant: str) -> Optional[str]:
        return self.ini_overrides.get((category, variant))

    def ini_summary(self) -> dict:
        overrides = self.load_ini()
        sections, entries = {}, []
        for (cat, var), impl in sorted(overrides.items()):
            sections.setdefault(cat, {})[var] = impl
            entries.append({"category": cat, "variant": var, "implementation": impl})
        info = self.get_registry_info(include_implementations=True)
        options = {}
        for cat, cat_data in sorted(info.items()):
            cat_opts = {
                var: sorted((var_data.get("implementations") or {}).keys())
                for var, var_data in sorted((cat_data.get("variants") or {}).items())
                if var_data.get("implementations")
            }
            if cat_opts:
                options[cat] = cat_opts
        return {
            "path": str(self.ini_path), "exists": self.ini_path.is_file(),
            "sections": sections, "entries": entries, "options": options,
        }

    def set_ini_override(self, category: str, variant: str, implementation: Optional[str] = None) -> dict:
        cat = str(category or "").strip()
        var = str(variant or "").strip()
        if not cat or not var:
            raise ValueError("category and variant are required")
        overrides = dict(self.load_ini())
        if implementation is None:
            existed = overrides.pop((cat, var), None) is not None
            path = self.save_ini(overrides)
            return {"path": str(path), "category": cat, "variant": var, "removed": existed,
                    "implementation": None,
                    "msg": f"removed {cat}.{var}" if existed else f"{cat}.{var} was not set"}
        impl = str(implementation).strip()
        if not impl:
            raise ValueError("category, variant, and implementation are required")
        if impl.lower() == "auto":
            existed = overrides.pop((cat, var), None) is not None
            path = self.save_ini(overrides)
            return {"path": str(path), "category": cat, "variant": var,
                    "implementation": None, "removed": existed, "msg": f"cleared {cat}.{var} (auto)"}
        info = self.get_registry_info(category=cat, variant=var, include_implementations=True)
        known = ((info.get(cat) or {}).get("variants") or {}).get(var, {}).get("implementations") or {}
        if known and impl not in known:
            raise ValueError(f"unknown implementation '{impl}' for {cat}.{var} (available: {sorted(known)})")
        overrides[(cat, var)] = impl
        path = self.save_ini(overrides)
        return {"path": str(path), "category": cat, "variant": var,
                "implementation": impl, "msg": f"set {cat}.{var} = {impl}"}

    def register_package(self, pkgname: str, modname: str):
        """
        Associate a pkgname to its modname and write this association in the lookup table "self.pkgname_modname", indexed by pkgname
        Note that register-wide (at a higher level than single variants or categories) packages must have all distinct names,
        as the resolve is at registry level, not at single variant/category one. 
        """
        if pkgname in self.pkgname_modname.keys():
            previous_module = self.pkgname_modname[pkgname]
            if previous_module == modname:
                return
            previous_file = self.modname_filepath.get(previous_module, previous_module)
            current_file=self.modname_filepath.get(modname, modname)
            if self.allow_overwrite is False:
                raise ValueError(f"Package {pkgname} is already present in module {previous_module}. Please use another name. ")
            else:
                print(f"WARNING: {pkgname} is defined both in {previous_file} (previous) and {current_file} (current). Current is overwriting previous. ")
        self.pkgname_modname[pkgname]=modname

    def import_module(self, modname: str):
        """
        A specific module is imported. A cache system ensures that if a modules' import fails, no more attempt will be done (self.failed_modules),
        conversely, modules are imported only once and then cached (self.imported_modules)
        Accept modname (str) as argument, returns the module with the specified name.
        """
        if modname in self.failed_modules:
            return None
        if modname in self.imported_modules:
            return self.imported_modules[modname]
        try:
            if modname in self.external_modules:
                self.imported_modules[modname] = self._import_file(modname, self.modname_filepath[modname])
                return self.imported_modules[modname]
            self.imported_modules[modname] = importlib.import_module(modname)
            return self.imported_modules[modname]
        except Exception:
            print(f"Import of {modname} in {self.modname_filepath.get(modname, '<unknown file>')} failed:")
            traceback.print_exc()
            self.failed_modules.append(modname)
            return None

    def import_package(self, pkgname: str):
        """
        A specific package is imported. A cache system ensures that if a package' import fails, no more attempt will be done (self.failed_packages),
        conversely, packages are imported only once and then cached (self.imported_packages). It works in tandem with import_module to import the module 
        containing the packages. On import_module's failure, also import package will fail. 
        Accept pkgname (str) as argument, returns the pkgname with the specified name, or None if it cannot be resolved.
        """
        if pkgname in self.failed_packages:
            return None
        if pkgname in self.imported_packages:
            return self.imported_packages[pkgname]
        modname=self.pkgname_modname.get(pkgname)
        if modname is None:
            print(f"WARNING: '{pkgname}' is not a package known to the registry, so it cannot be imported.")
            self.failed_packages.append(pkgname)
            return None
        _module=self.import_module(modname)
        if not _module:
            self.failed_packages.append(pkgname)
            return None
        try:
            package = getattr(_module, pkgname)
        except AttributeError:
            print(f"WARNING: module {self.modname_filepath.get(modname, modname)} has no '{pkgname}' attribute.")
            self.failed_packages.append(pkgname)
            return None
        self.imported_packages[pkgname] = package
        return package

    def package_importable(self, requirement: str) -> bool:
        """True if `requirement` (an external library declared in `requires`) can be imported here.
        The outcome is cached, so a missing library costs one import attempt per process."""
        if requirement not in self.importable_packages:
            try:
                importlib.import_module(requirement)
                self.importable_packages[requirement] = True
            except Exception:
                self.importable_packages[requirement] = False
        return self.importable_packages[requirement]

    def walk_py_files(self):
        """Get dotted_modname and filepath for every .py file under root_path, without importing anything """
        for py in self.root_path.rglob("*.py"):
            parts = py.relative_to(self.root_path).with_suffix("").parts
            modname = ".".join((self.root_modname, *parts)) if parts else self.root_modname
            self.modname_filepath[modname]=py

    def walk_asset_plugins(self):
        """Add MATFORMER_ASSETS/extra_plugins to the scan, so custom modules can live outside the
        repo and still be registered. No assets folder (or no plugins folder) => nothing happens."""
        from matformer.utils import matformer_assets
        folder = matformer_assets.area('extra_plugins')
        if folder is None or not folder.is_dir():
            return []
        added = []
        for py in sorted(folder.rglob("*.py")):
            parts = py.relative_to(folder).with_suffix("").parts
            if any(part.startswith(('.', '__pycache__')) for part in parts):
                continue
            modname = "_matformer_plugin_" + "_".join(re.sub(r'\W|^(?=\d)', '_', part) for part in parts)
            self.modname_filepath[modname] = py
            self.external_modules.add(modname)
            added.append(modname)
        if added and env_variables.registry_verbose:
            print(f"Registry: scanning {len(added)} extra plugin(s) from {folder}")
        return added

    def _import_file(self, modname: str, filepath):
        """Import a python file that lives outside any package, under a synthetic module name."""
        spec = importlib.util.spec_from_file_location(modname, filepath)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {filepath}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[modname] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(modname, None)
            raise
        return module

    def ast_scan(self):
        """Two-pass AST scan.

        Pass 1: collect class bases and line numbers for every class in every file,
                so the inheritance graph is complete.
        Pass 2: process @register / @register_dataclass decorators, which may
                need to walk the (now fully-populated) inheritance graph.
        """
        # ---- Pass 0: parse every file once and keep the trees around ----
        trees = {}
        for modname, filepath in self.modname_filepath.items():
            try:
                trees[modname] = ast.parse(filepath.read_text())
            except Exception as e:
                print(f"File {filepath} not loaded, exception: {e}")

        # ---- Pass 1: build the inheritance graph ----
        for modname, tree in trees.items():
            defined = set()
            imported = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    base_names = {
                        b.id if isinstance(b, ast.Name) else getattr(b, 'attr', None)
                        for b in node.bases
                    }
                    # Drop the None that comes from non-Name/Attribute bases
                    base_names.discard(None)
                    self.class_bases[node.name] = base_names
                    self.class_lines[node.name] = (node.lineno, node.end_lineno)
                    self.class_module[node.name] = modname
                    defined.add(node.name)
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    for alias in node.names:
                        imported[alias.asname or alias.name] = node.module
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        imported[alias.asname or alias.name] = alias.name
            self.module_defined[modname] = defined
            self.module_imports[modname] = imported

        # ---- Pass 2: invoke the registration logic ----
        for modname, tree in trees.items():
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                for decorator in node.decorator_list:
                    if not isinstance(decorator, ast.Call):
                        continue
                    if not isinstance(decorator.func, ast.Attribute):
                        continue
                    if decorator.func.attr not in self.register_types:
                        continue
                    self.register_package(pkgname=node.name, modname=modname)
                    self._register(node=node, decorator_call=decorator, modname=modname)

    def _register(self, node: ast.ClassDef, decorator_call: ast.Call, modname: str):
        pkgname=node.name
        location = f"{self.modname_filepath.get(modname, modname)}:{node.lineno}"
        args=[a.value for a in decorator_call.args if isinstance(a,ast.Constant)]
        _kwargs={}
        for kw in decorator_call.keywords:
            if kw.arg is None:
                print(f"WARNING: unpacked argument in the registry call of {pkgname} ({location}): **kwargs in a registry decorator cannot be parsed, it is ignored.")
                continue
            try:
                _kwargs[kw.arg]=ast.literal_eval(kw.value)
            except Exception as e:
                print(f"WARNING: cannot evaluate the '{kw.arg}' argument of the registry call of {pkgname} ({location}); it is ignored: {e}. "
                      f"Registry decorator arguments must be literals (strings, numbers, lists, dicts).")
        _type=decorator_call.func.attr
        if _type == 'register_commands':
            if len(args) != 1:
                raise ValueError(f"The registry call of {pkgname} ({location}) must be @registry.register_commands(namespace). Parsed arguments: {args}")
            unknown_cmd = set(_kwargs) - self.allowed_commands_kwargs
            if unknown_cmd:
                print(f"WARNING: unknown argument(s) {sorted(unknown_cmd)} in the register_commands call of {pkgname} ({location}). "
                      f"Supported arguments: {sorted(self.allowed_commands_kwargs)}")
            namespace = str(args[0])
            self.commands[namespace] = RegisteredCommands(namespace=namespace, pkgname=pkgname, registry=self, _kwargs=_kwargs)
            return
        if _type == 'register_gui_panel':
            if len(args) != 1:
                raise ValueError(f"The registry call of {pkgname} ({location}) must be @registry.register_gui_panel(panel_id, ...). Parsed arguments: {args}")
            unknown_gp = set(_kwargs) - self.allowed_gui_panel_kwargs
            if unknown_gp:
                print(f"WARNING: unknown argument(s) {sorted(unknown_gp)} in the register_gui_panel call of {pkgname} ({location}). "
                      f"Supported arguments: {sorted(self.allowed_gui_panel_kwargs)}")
            panel_id = str(args[0])
            self.gui_panels[panel_id] = RegisteredGuiPanel(
                panel_id=panel_id, pkgname=pkgname, registry=self, _kwargs=_kwargs,
                source_file=self.modname_filepath.get(modname),
            )
            return
        if _type == 'register_documentation':
            if len(args) != 2:
                raise ValueError(f"The registry call of {pkgname} ({location}) must be @registry.register_documentation(category, variant). Parsed arguments: {args}")
            category, variant = str(args[0]), str(args[1])
            short_desc, docstr = self._extract_documentation(node)
            self.registry[category].name = self.registry[category].name or category
            self.registry[category].register_documentation(
                variant=variant, pkgname=pkgname, short_description=short_desc, docstring=docstr
            )
            return
        unknown = set(_kwargs) - self.allowed_register_kwargs
        if unknown:
            print(f"WARNING: unknown argument(s) {sorted(unknown)} in the registry call of {pkgname} ({location}). "
                  f"Supported arguments: {sorted(self.allowed_register_kwargs)}")
        if _type=='register':
            if len(args)!=3:
                raise ValueError(f"The registry call of {pkgname} ({location}) must be @registry.register(category, variant, implementation). Parsed arguments: {args}")
            category=args[0]
            variant=args[1]
            implementation=args[2]
            self.registry[category].name = self.registry[category].name or category 
            self.registry[category].register_implementation(variant=variant, implementation=implementation, pkgname=pkgname, _kwargs=_kwargs)
        elif _type == 'register_dataclass':
            if len(args)!=2:
                raise ValueError(f"The registry call of {pkgname} ({location}) must be @registry.register_dataclass(category, variant). Parsed arguments: {args}")
            category=args[0]
            variant=args[1]
            is_multi = self._class_inherits_from(pkgname, 'MatformerMultiConfig')
            self.registry[category].name = self.registry[category].name or category
            self.registry[category].register_definition(variant=variant, pkgname=pkgname, default=_kwargs.get('default', False), is_multi=is_multi)
        else:
            print(f"WARNING: wrong {_type} registry call in {location}")  

    def _class_inherits_from(self, clsname: str, target: str, visited: Optional[set] = None) -> bool:
        """
        Walk up the inheritance chain of 'clsname' (using base-class names collected via AST) to check whether it inherits from 'target'.
        """
        if visited is None:
            visited = set()
        if clsname in visited:
            return False  # avoid infinite loops on cyclic/self-referential bases
        visited.add(clsname)

        direct_bases = self.class_bases.get(clsname, set())
        if target in direct_bases:
            return True

        for base_name in direct_bases:
            if self._class_inherits_from(base_name, target, visited):
                return True

        return False
    def register(self, *args, **kwargs):
        return _keep_class

    def register_dataclass(self, category=None, variant=None, *args, **kwargs):
        if category is None or variant is None:
            return _keep_class
        def _stamp(cls):
            if getattr(cls, "_matformer_category", None) is None:
                cls._matformer_category = category
                cls._matformer_variant = variant
            return cls
        return _stamp

    def register_commands(self, *args, **kwargs):
        return _keep_class

    @staticmethod
    def _extract_documentation(node: ast.ClassDef) -> tuple[str, str]:
        """Extract `short_description` and `docstring` string literals from a documentation class body."""
        short_desc, docstr = "", ""
        for stmt in node.body:
            target_name, value_node = None, None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target_name, value_node = stmt.targets[0].id, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                target_name, value_node = stmt.target.id, stmt.value
            if target_name in ("short_description", "docstring") and isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
                cleaned = inspect.cleandoc(value_node.value)
                if target_name == "short_description":
                    short_desc = cleaned
                else:
                    docstr = cleaned
        if not docstr:
            docstr = ast.get_docstring(node) or ""
        return short_desc, docstr

    def register_gui_panel(self, *args, **kwargs):
        return _keep_class

    def register_documentation(self, *args, **kwargs):
        return _keep_class

    def get_documentation(self, category: str, variant: str, relative: bool = True) -> Optional[dict]:
        """Return the registered documentation object for `(category, variant)`, or None."""
        cat_obj = self.registry.get(category)
        if cat_obj is None or variant not in cat_obj.variants:
            return None
        doc = cat_obj.variants[variant].documentation
        if doc is None:
            return None
        filepath = self._get_filepath(doc["pkgname"], relative=relative)
        line_start, line_end = self.class_lines.get(doc["pkgname"]) or (None, None)
        return {
            **doc,
            "filepath": str(filepath) if filepath else None,
            "line_start": line_start,
            "line_end": line_end,
        }

    def add_gui_panel(self, panel_id: str, *, title: str = "", slot: str = "task_inspector",
                      toml: Optional[str] = None, toml_str: Optional[str] = None,
                      plugin_kind: Any = None, when: str = "mounted", order: int = 50,
                      description: str = "", metadata: Optional[dict] = None,
                      source_file: Optional[Path] = None) -> RegisteredGuiPanel:
        """Dynamically register a declarative GUI panel at runtime (useful for tests & notebooks)."""
        entry = RegisteredGuiPanel(
            panel_id=panel_id,
            pkgname=f"<runtime:{panel_id}>",
            registry=self,
            _kwargs={
                "title": title, "slot": slot, "toml": toml, "toml_str": toml_str,
                "plugin_kind": plugin_kind, "when": when, "order": order,
                "description": description, "metadata": metadata or {},
            },
            source_file=source_file,
        )
        self.gui_panels[str(panel_id)] = entry
        return entry

    def get_gui_panel(self, panel_id: str) -> Optional[RegisteredGuiPanel]:
        return self.gui_panels.get(panel_id)

    def list_gui_panels(self, slot: Optional[str] = None) -> list[RegisteredGuiPanel]:
        """Registered declarative GUI panels, optionally filtered by UI slot and sorted by order."""
        entries = list(self.gui_panels.values())
        if slot is not None:
            entries = [e for e in entries if e.slot == slot]
        return sorted(entries, key=lambda e: (e.order, e.title.lower(), e.panel_id))

    def list_commands(self, relative: bool = True) -> dict:
        """Registered command namespaces without importing any module."""
        return {
            ns: {
                "namespace": ns,
                "pkgname": entry.pkgname,
                "filepath": str(self._get_filepath(entry.pkgname, relative=relative) or ""),
                "description": entry.description,
                "expose_meta": entry.expose_meta,
                "server_only": entry.server_only,
            }
            for ns, entry in sorted(self.commands.items())
        }

    def get_commands(self, namespace: str):
        """Import and return the MatformerCommands class registered for `namespace`."""
        entry = self.commands.get(namespace)
        if entry is None:
            raise ValueError(f"Unknown command namespace '{namespace}'. Available: {sorted(self.commands)}")
        cls = self.import_package(entry.pkgname)
        if cls is None:
            raise ImportError(f"Could not import command class '{entry.pkgname}' for '{namespace}'")
        # Stamp the @register_commands kwargs onto the class once, so the CLI, the docs and the
        # server all read namespace/description/expose_meta from one place and never from the ABC.
        cls.namespace = cls.namespace or entry.namespace
        cls.description = cls.description or entry.description
        cls.expose_meta = cls.expose_meta or entry.expose_meta
        cls.server_only = cls.server_only or entry.server_only
        return cls

    def create_commands(self, namespace: str, **kwargs):
        """Instantiate the MatformerCommands class registered for `namespace`."""
        return self.get_commands(namespace)(**kwargs)


    # Main API
    def implementation_unavailable_reason(self, impl: RegisteredImplementation) -> Optional[str]:
        """Reason (str) why an implementation cannot run here, or None if it looks usable.
        Checks, in order: the `requires` libraries, the outcome of a previously run _test() and the
        importability of the class. The _test() itself is NOT run here: availability tests happen at
        instantiation time (see run_implementation_test), so the registry stays completely lazy."""
        for pkg in impl.requires:
            if not self.package_importable(pkg):
                return f"the required library '{pkg}' is not installed"
        previous_test = self.test_results.get(impl.pkgname)
        if previous_test is not None:
            return f"availability test failed: {previous_test}"
        if impl.get_implementation() is None:
            return "the implementation class could not be imported"
        return None

    def constraints_unavailable_reason(self, impl: RegisteredImplementation, active: dict) -> Optional[str]:
        """Reason (str) why an implementation doesn't satisfy the active constraints, else None.
        An implementation declaring no constraints at all is universal and is never filtered out.
        Otherwise two styles can be used, also together:
          * constraints=['is_inference'] is a list of what the kernel supports (an hypothetical
            FlashInfer usable only for inference): it is skipped as soon as an active constraint is
            not among them;
          * constraints={'is_training': False} declares an explicit incompatibility: everything not
            mentioned stays compatible.
        """
        declared = impl.constraints
        if not declared:
            return None
        declares_capabilities = any(declared.values())
        for name in active:
            if not active[name]: # A constraint mapped to False is simply not active
                continue
            if declared.get(name) is False:
                return f"is incompatible with the required constraint '{name}'"
            if declares_capabilities and name not in declared:
                return f"does not support the required constraint '{name}'"
        return None

    def set_default_constraints(self, constraints: Any):
        self.default_constraints = _parse_constraints(constraints)
        return self.default_constraints

    def scoped_constraints(self, constraints: Any):
        """Temporarily merge `constraints` into default_constraints without leaking globally."""
        from contextlib import contextmanager
        @contextmanager
        def _ctx():
            prev = dict(self.default_constraints)
            self.default_constraints = {**prev, **_parse_constraints(constraints)}
            try:
                yield
            finally:
                self.default_constraints = prev
        return _ctx()

    def announce(self, category: str, variant: str, implementation_name: str, source: str, active_constraints: dict):
        """Report the chosen implementation once per (variant, implementation, constraints)"""
        key = (category, variant, implementation_name, source, tuple(sorted(active_constraints.items())))
        if key in self.announced:
            return
        self.announced.add(key)
        constraint_note = ""
        if active_constraints:
            asked = ", ".join(f"{name}={value}" for name, value in sorted(active_constraints.items()))
            constraint_note = f" [requested constraints: {asked}]"
        print(f"Implementation {implementation_name} was chosen for {category}.{variant} ({source}){constraint_note}")

    def active_constraints(self, constraints: Any) -> dict:
        active = dict(self.default_constraints)
        active.update(_parse_constraints(constraints))
        return active

    def run_implementation_test(self, impl: RegisteredImplementation):
        """Run the class-level _test() of an implementation, once per process.

        Called at instantiation time (never during the registry's lazy discovery): the outcome is
        stored in self.test_results. _test() is a @staticmethod returning True; any raised exception or a
        False return means the implementation cannot be used here. Raises ImplementationNotAvailable
        on failure, so the caller goes on with the next implementation of the variant.
        """
        if impl.pkgname in self.test_results:
            failure = self.test_results[impl.pkgname]
            if failure is not None:
                raise ImplementationNotAvailable(f"availability test previously failed: {failure}")
            return
        cls = impl.get_implementation()
        test = getattr(cls, '_test', None) if cls is not None else None
        if test is None:
            self.test_results[impl.pkgname] = None # No test defined: nothing to check, remember not to look again
            return
        failure = None
        try:
            if self.call_implementation_test(test, cls) is False:
                failure = "_test() returned False"
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        self.test_results[impl.pkgname] = failure
        if failure is not None:
            print(f"NOTE: {impl.describe()} failed its availability test and will be skipped: {failure}")
            raise ImplementationNotAvailable(f"availability test failed: {failure}")

    def run_config_test(self, impl: RegisteredImplementation, cls, kwargs: dict):
        """Optional per-call test `_test_config(**kwargs)` for config-dependent compatibility.
        Unlike `_test()`, outcomes are NOT cached globally so the implementation stays available
        for other configs (e.g. GigatokenTokenizer falling back for unsupported tokenizers)."""
        test = getattr(cls, '_test_config', None)
        if test is None:
            return
        try:
            ok = test(**kwargs)
        except ImplementationNotAvailable:
            raise
        except Exception as error:
            raise ImplementationNotAvailable(f"_test_config() raised {type(error).__name__}: {error}") from error
        if ok is False:
            raise ImplementationNotAvailable("_test_config() returned False for this configuration")

    @staticmethod
    def call_implementation_test(test, cls):
        """Invoke an implementation's _test(). A @staticmethod is expected, but a plain
        `def _test(cls)` is tolerated"""
        positional = [p for p in inspect.signature(test).parameters.values()
                      if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        if positional and positional[0].default is inspect.Parameter.empty:
            return test(cls)
        return test()

    def get_definition(self, category: str, variant: Optional[str] = None):
        if category not in self.registry.keys():
            raise ValueError(f"{category} is not a category registered in the Register. Available categories: {self.registry.keys()}")
        return self.registry[category].get_definition(variant)
    def get_definition_defaults(self,category:str, variant: Optional[str]=None):
        return self.get_definition(category,variant).from_dict({}).asdict()
    def create(self, category: str, variant: str, preferred: Optional[str] = None,
               constraints: Optional[Any] = None, **kwargs):
        """Instantiate a module through the registry, e.g. registry.create('attention', 'normal', ...).
        `constraints` (ex. ['is_training']) skips the implementations that don't support it; when it
        is omitted the global default constraints are used (see set_default_constraints)."""
        if category not in self.registry.keys():
            raise ValueError(f"{category} is not a category registered in the Register. Available categories: {self.registry.keys()}")        
        return self.registry[category].get_instance(variant, preferred=preferred, constraints=constraints, **kwargs)

    def get_class(self, category: str, variant: str, preferred: Optional[str] = None):
        """Return the highest-priority implementation class for (category, variant) without instantiating it."""
        cat = self.registry.get(category)
        if not cat or variant not in cat.variants:
            raise ValueError(f"Unknown registry entry '{category}.{variant}'.")
        impls = cat.variants[variant].implementations
        if not impls:
            raise NoImplementationAvailable(f"Variant '{variant}' (category '{category}') has no implementations.")
        ordered = []
        for choice in (preferred, os.environ.get(f"MATFORMER_{category.upper()}_{variant.upper()}"),
                       self.ini_preferred(category, variant)):
            if choice and choice in impls and choice not in ordered:
                ordered.append(choice)
        for impl in sorted(impls.values(), key=lambda i: (-i.priority, i.implementation_name)):
            if impl.implementation_name not in ordered:
                ordered.append(impl.implementation_name)
        for name in ordered:
            cls = impls[name].get_implementation()
            if cls is not None:
                return cls
        raise NoImplementationAvailable(f"No importable implementation for '{category}.{variant}'.")

    def identify(self, module) -> tuple[Optional[str], Optional[str]]:
        """Return registry (category, variant) for `module`, using stamps first then fallback lookup."""
        cat = getattr(module, "_matformer_category", None)
        if cat is not None:
            return cat, getattr(module, "_matformer_variant", None)
        cls_name = type(module).__name__
        for c_name, c_obj in self.registry.items():
            for v_name, v_obj in c_obj.variants.items():
                for impl in v_obj.implementations.values():
                    if impl.pkgname == cls_name:
                        return c_name, v_name
        import torch.nn as nn
        for torch_cls, identity in (
            (nn.Linear, ("linear", "linear")),
            (nn.Embedding, ("embedding", "embedding")),
            (nn.Conv1d, ("conv", "conv1d")),
            (nn.Conv2d, ("conv", "conv2d")),
            (nn.Conv3d, ("conv", "conv3d")),
            (nn.LayerNorm, ("norm", "layernorm")),
            (nn.RMSNorm, ("norm", "rmsnorm")),
        ):
            if isinstance(module, torch_cls):
                return identity
        return None, None

    def list_categories(self, defined_only: bool = True, multi_only: bool = False) -> list:
        """Category names, as used to validate the sections of a config file. By default only the
        categories that have a dataclass definition are returned; `multi_only` keeps the categories
        that accept more than one section (a listed group in the YAML)."""
        defined = [name for name, category in self.registry.items() if not defined_only or category.has_definition]
        if not multi_only:
            return defined
        return [name for name in defined if self.registry[name].is_multi]

    def dataclass_variants(self, category: str, *, include_aliases: bool = False) -> list[str]:
        cat = self.registry.get(category)
        if not cat:
            return []
        out = []
        for var, vobj in cat.variants.items():
            if not vobj.definition:
                continue
            try:
                if self.get_definition(category, var) is not None:
                    out.append(var)
            except Exception:
                continue
        if include_aliases and category == "model" and "default" in out and "language_model" not in out:
            out.append("language_model")
        return sorted(out)

    def resolve_variant(self, category: str, variant: Optional[str] = None) -> tuple[Optional[str], dict]:
        if category == "model":
            if variant == "language_model":
                return "default", {"model_class": "language_model"}
            if variant in (None, "", "default"):
                return "default", {}
            return variant, {"model_class": variant}
        return variant, {}

    def variant_of(self, category: str, inst) -> str:
        if category == "model" and type(inst).__name__ == "ModelConfig":
            if getattr(inst, "model_class", None) == "language_model":
                return "language_model"
        v = getattr(inst, "_matformer_variant", None) or getattr(type(inst), "_matformer_variant", None)
        if v:
            return v
        cat = self.registry.get(category)
        if cat:
            cls_name = type(inst).__name__
            for var, vobj in cat.variants.items():
                if vobj.definition == cls_name:
                    return var
        return type(inst).__name__
    # Documentation helpers
    def _get_filepath(self, pkgname: str, relative: bool = True) -> Optional[Path]:
        """Return the file path for a given package name, if known.
        
        Args:
            pkgname: The package/class name to look up
            relative: If True, return path relative to self.root_path; 
                     if False, return absolute path
        """
        modname = self.pkgname_modname.get(pkgname)
        if modname:
            path = self.modname_filepath.get(modname)
            if path and relative:
                try:
                    return path.relative_to(self.root_path)
                except ValueError:
                    # If path is not under root_path, return as-is
                    return path
            return path
        return None

    # ------------------------------------------------------------------ AST dataclass view

    def _ast_classdef(self, name: str, context: Optional[str] = None):
        """(lines, ClassDef, modname) of a class seen by the AST scan; it reads the source files
        the scan already indexed, so nothing is imported and the result is machine-independent.
        'context' is the module where the name was referenced: the same file wins, then one of
        its imports; the registration table is the fallback, so homonyms resolve correctly."""
        modname = None
        if context:
            if name in self.module_defined.get(context, ()):
                modname = context
            else:
                source = self.module_imports.get(context, {}).get(name)
                if source and name in self.module_defined.get(source, ()):
                    modname = source
        modname = modname or self.pkgname_modname.get(name) or self.class_module.get(name)
        if modname is None:
            return None, None, None
        if modname in self._ast_trees:
            lines, tree = self._ast_trees[modname]
        else:
            path = self.modname_filepath.get(modname)
            if path is None:
                return None, None, None
            try:
                source = path.read_text()
                tree = ast.parse(source)
            except (OSError, SyntaxError, UnicodeDecodeError):
                return None, None, None
            lines = source.splitlines()
            self._ast_trees[modname] = (lines, tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == name:
                return lines, node, modname
        return None, None, None

    @staticmethod
    def _ast_trailing_comment(lines: list, lineno: int) -> str:
        """The '# ...' comment at the end of a source line, outside string literals."""
        line = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
        quote = None
        for position, char in enumerate(line):
            if quote:
                if char == quote:
                    quote = None
            elif char in "\"'":
                quote = char
            elif char == "#":
                return line[position + 1:].strip()
        return ""

    @staticmethod
    def _ast_field_default(stmt) -> Optional[str]:
        """The declared default as source text: the literal itself, or the content of a
        field(...) call (default=..., or [] / {} for a plain default_factory). None if required."""
        if stmt.value is None:
            return None
        value = stmt.value
        if isinstance(value, ast.Call) and ast.unparse(value.func) == "field":
            keywords = {kw.arg: kw.value for kw in value.keywords if kw.arg}
            if "default" in keywords:
                return ast.unparse(keywords["default"])
            factory = keywords.get("default_factory")
            if factory is not None:
                name = ast.unparse(factory)
                return {"list": "[]", "dict": "{}", "tuple": "()", "set": "set()"}.get(name, f"{name}()")
            return None
        return ast.unparse(value)

    def _ast_own_fields(self, lines: list, node) -> list:
        """The annotated dataclass fields declared directly in one class body, with the same
        comment conventions matformer.utils.schema reads: a trailing '#' documents the field,
        a standalone '#' above a group names the section."""
        fields = []
        body_indent = node.body[0].col_offset if node.body else 4
        current_section = None
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                annotation = ast.unparse(stmt.annotation).replace("typing.", "")
                if stmt.target.id.startswith("_") or annotation.startswith("ClassVar"):
                    continue
                comments = []
                index = stmt.lineno - 2
                while index >= 0:
                    stripped = lines[index].strip()
                    indent = len(lines[index]) - len(lines[index].lstrip())
                    if not stripped and not comments:
                        index -= 1
                        continue
                    if stripped.startswith("#") and indent == body_indent:
                        comments.append(stripped.lstrip("#").strip())
                        index -= 1
                        continue
                    break
                if len(comments) == 1:
                    current_section = comments[0]
                elif len(comments) > 1:
                    current_section = None
                fields.append({"name": stmt.target.id, "type": annotation,
                               "default": self._ast_field_default(stmt),
                               "doc": self._ast_trailing_comment(lines, stmt.end_lineno),
                               "section": current_section, "owner": node.name})
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                current_section = None
        return fields

    def ast_dataclass_fields(self, pkgname: str) -> Optional[dict]:
        """A dataclass described from its source: no import, so the same pages come out of every
        machine and no heavy dependency is loaded just to document a configuration section.
        Inheritance is walked through the scan's class graph, so the result mirrors what
        dataclasses.fields would return: base fields first, redefinitions keep their position.
        Returns {"doc": class docstring, "fields": [{name, type, default, doc, section,
        owner, inherited}]} with default as source text, or None if the class is unknown."""
        lines, node, origin = self._ast_classdef(pkgname)
        if node is None:
            return None
        chain = []
        visited = set()

        def visit(name: str, context: Optional[str], depth: int = 0) -> None:
            if name in visited or depth > 30:
                return
            visited.add(name)
            if name == pkgname:
                owner_lines, owner_node, owner_module = lines, node, origin
            else:
                owner_lines, owner_node, owner_module = self._ast_classdef(name, context)
                if owner_node is None:
                    return
            # Resolve this class' bases from the module where the class is defined.
            for base in owner_node.bases:
                visit(base.id if isinstance(base, ast.Name) else getattr(base, "attr", ""),
                      owner_module, depth + 1)
            chain.append((owner_lines, owner_node))

        visit(pkgname, origin)
        fields: dict = {}
        order: list = []
        for owner_lines, owner_node in chain:            # base first, like dataclass field order
            for entry in self._ast_own_fields(owner_lines, owner_node):
                if entry["name"] not in fields:
                    order.append(entry["name"])
                fields[entry["name"]] = entry
        result = [fields[name] for name in order]
        for entry in result:
            entry["inherited"] = entry["owner"] != pkgname
        return {"doc": ast.get_docstring(node) or "", "fields": result}

    def test_status(self, impl: RegisteredImplementation) -> str:
        """Outcome of the availability test of an implementation, for introspection: 'passed',
        'failed: <reason>' or 'not tested' (no _test() yet, or nothing instantiated so far).
        Purely introspective: it never imports anything, keeping the registry lazy."""
        failure = self.test_results.get(impl.pkgname, 'not tested')
        if failure == 'not tested':
            return failure
        return f"failed: {failure}" if failure else "passed"

    def get_registry_info(
        self,
        category: Optional[str] = None,
        variant: Optional[str] = None,
        implementation: Optional[str] = None,
        include_definitions: bool = True,
        include_implementations: bool = True,
        as_json: bool = False,
        relative_filepath: bool = False
    ):
        """
        Return a nested dictionary describing the registry contents.
        Optionally filter by category, variant, or implementation name.
        If `as_json` is True, return a JSON string instead of a dict.
        """
        info = {}
        for cat_name, cat_obj in self.registry.items():
            if category is not None and cat_name != category:
                continue

            cat_info = {
                "default_variant": cat_obj.default_variant,
                "variants": {},
            }

            for var_name, var_obj in cat_obj.variants.items():
                if variant is not None and var_name != variant:
                    continue

                var_info = {}

                if include_definitions and var_obj.definition:
                    filepath = self._get_filepath(var_obj.definition, relative=relative_filepath)
                    line_start, line_end = self.class_lines.get(var_obj.definition) or (None, None)
                    var_info["definition"] = {
                        "pkgname": var_obj.definition,
                        "filepath": str(filepath) if filepath else None,
                        "line_start": line_start,
                        "line_end": line_end
                    }

                if var_obj.documentation:
                    doc = var_obj.documentation
                    filepath = self._get_filepath(doc["pkgname"], relative=relative_filepath)
                    line_start, line_end = self.class_lines.get(doc["pkgname"]) or (None, None)
                    var_info["documentation"] = {
                        "pkgname": doc["pkgname"],
                        "filepath": str(filepath) if filepath else None,
                        "line_start": line_start,
                        "line_end": line_end,
                        "short_description": doc["short_description"],
                        "docstring": doc["docstring"],
                    }

                if include_implementations:
                    impls = {}
                    for impl_name, impl_obj in var_obj.implementations.items():
                        if implementation is not None and impl_name != implementation:
                            continue
                        filepath = self._get_filepath(impl_obj.pkgname, relative=relative_filepath)
                        line_start, line_end = self.class_lines.get(impl_obj.pkgname) or (None, None)
                        impls[impl_name] = {
                            "pkgname": impl_obj.pkgname,
                            "filepath": str(filepath) if filepath else None,
                            "line_start": line_start,
                            "line_end": line_end,                            
                            "priority": impl_obj.priority,
                            "requires": impl_obj.requires,
                            "constraints": impl_obj.constraints,
                            "test": self.test_status(impl_obj),
                            "metadata": impl_obj.metadata,
                        }
                    if impls:  # only include if non‑empty after filtering
                        var_info["implementations"] = impls

                if var_info:
                    cat_info["variants"][var_name] = var_info

            if cat_info["variants"]:
                info[cat_name] = cat_info

        if as_json:
            import json
            return json.dumps(info, indent=2, default=str)
        return info

    def print_registry(
        self,
        category: Optional[str] = None,
        variant: Optional[str] = None,
        implementation: Optional[str] = None,
        relative_filepath: Optional[bool] = False
    ):
        """Print a human‑readable tree of the registry (with optional filters)."""
        info = self.get_registry_info(category=category, variant=variant, implementation=implementation,
                                      relative_filepath=relative_filepath)
        for cat_name, cat_info in info.items():
            print(f"Category: {cat_name}")
            if cat_info.get("default_variant"):
                print(f"  Default variant: {cat_info['default_variant']}")
            for var_name, var_info in cat_info["variants"].items():
                print(f"  Variant: {var_name}")
                if "definition" in var_info:
                    d = var_info["definition"]
                    print(f"    Definition: {d['pkgname']} (file: {d['filepath']}, lines {d['line_start']}-{d['line_end']})")
                if "implementations" in var_info:
                    for impl_name, impl_info in var_info["implementations"].items():
                        print(f"    Implementation: {impl_name} (priority={impl_info['priority']})")
                        print(f"      Package: {impl_info['pkgname']}")
                        print(f"      File: {impl_info['filepath']} (lines {impl_info['line_start']}-{impl_info['line_end']})")
                        if impl_info.get("requires"):
                            print(f"      Requires: {impl_info['requires']}")
                        if impl_info.get("constraints"):
                            print(f"      Constraints: {impl_info['constraints']}")
                        if impl_info.get("test") and impl_info["test"] != "not tested":
                            print(f"      Test: {impl_info['test']}")
                        if impl_info.get("metadata"):
                            print(f"      Metadata: {impl_info['metadata']}")    
