# Python API

Everything on this page can be used directly from the package, for example as `casewise.train`. The exception is `CasingClass`, but you can use plain text such as `"title"` in its place. Everything else in the package is internal and may change without notice.

This page is generated from the source code. Follow the *[source]* links to read it.

## Preparing a corpus

```{eval-rst}
.. currentmodule:: casewise

.. autofunction:: prepare

.. autoclass:: PreparationReport
```

## Training

```{eval-rst}
.. currentmodule:: casewise

.. autofunction:: train
```

## Restoring text

```{eval-rst}
.. currentmodule:: casewise

.. autoclass:: Truecaser
   :members:
```

## Measuring quality

```{eval-rst}
.. currentmodule:: casewise

.. autofunction:: evaluate

.. autoclass:: EvaluationReport

.. autoclass:: ClassScore

.. autoclass:: casewise.casing.CasingClass
```

## Finding the best settings

```{eval-rst}
.. currentmodule:: casewise

.. autofunction:: casewise.optimise

.. autoclass:: OptimisationReport

.. autoclass:: Trial
```

## Settings

```{eval-rst}
.. currentmodule:: casewise

.. autofunction:: load_settings

.. autoclass:: Settings

.. autoclass:: PreparationConfig

.. autoclass:: TrainingConfig

.. autoclass:: SearchSpace

.. autoclass:: ResourceLimits

.. autoclass:: InferenceConfig
```

## Tokenizers

```{eval-rst}
.. currentmodule:: casewise

.. autoclass:: Tokenizer
   :members:

.. autoclass:: UnicodeTokenizer
   :members:
```

## Errors

```{eval-rst}
.. currentmodule:: casewise

.. autoexception:: CasewiseError
   :show-inheritance:

.. autoexception:: ConfigurationError
   :show-inheritance:

.. autoexception:: CorpusError
   :show-inheritance:

.. autoexception:: MissingDependencyError
   :show-inheritance:

.. autoexception:: ModelFormatError
   :show-inheritance:
```
