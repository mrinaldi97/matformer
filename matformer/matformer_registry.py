#matformer/matformer_registry.py
#@TODO: Considered that this no longer just instantiate the registry but also the server, the matformer_asset and, at this point, let's import also the env_variables 
#@ Thus, this file could be renamed to matformer_globals, as it no longer just instantiate the registry and, for this reason, we no longer need to call the file in utils/ matformer_registry_implementation but just matformer_registry
#@ Those are simply file name changes, but a good use of find and grep is required to avoid breaking imports

from matformer.utils import matformer_assets
matformer_assets.bootstrap()
from matformer.utils.gpu import accelerator
from matformer.utils.matformer_registry_implementation import MatformerRegistry
registry = MatformerRegistry()
registry.populate_registry()
from matformer.interface.server import start_server
start_server()
