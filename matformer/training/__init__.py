def __getattr__(name: str):
    if name == "LearningSignal":
        from .learning_signals.learning_signals import LearningSignal
        return LearningSignal
    if name == "LearningSignalSelector":
        from .learning_signals_selectors.learning_signals_selectors import LearningSignalSelector
        return LearningSignalSelector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
