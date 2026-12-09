"""Parameter spaces with a Cartesian testing grid and configurable initial training sets.

``ParameterSpace`` defines the shared arrays and persistence interface. ``GridParameterSpace``
selects a regular subset along each axis. ``RandomParameterSpace`` samples testing rows without
replacement. Subclasses implement only initial training selection.
"""

from    .ParameterSpace    import  ParameterSpace;
from    .Grid              import  GridParameterSpace;
from    .Random            import  RandomParameterSpace;

__all__ = ["ParameterSpace", "GridParameterSpace", "RandomParameterSpace"];
