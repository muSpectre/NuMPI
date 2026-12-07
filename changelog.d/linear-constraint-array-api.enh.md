`LinearConstraint` accepts weights of any array-API namespace (e.g.
CuPy arrays on a GPU); `multiplier`, `tangent` and `project` then stay in that
namespace and on that device
