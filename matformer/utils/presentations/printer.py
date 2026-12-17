class MatformerPrinter:
    def __init__(self, rank=0, world_size=None):
        pass
    def print(string, provenance=None, kind=None, on_rank='errors_only', once=False)
        kind = 'general' if kind is None else kind
        assert kind in ['info','warning','error','general']
        assert on_rank in ['once','always','errors_only']
        # Env var overwrite "on_rank"
        # Env var can overwrite "once"
        if self.rank != 0:
            if on
                _type()

class DefaultPrinter(MatformerPrinter):
    def __init__(self,rank=0):
        super.__init__(self,rank)
    def _type(string,provenance,kind):
        
