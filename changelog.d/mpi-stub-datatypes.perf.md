The MPI stub describes a block of an array as one chunk per contiguous run
(a whole array as a single chunk) instead of one per element built in a
Python loop, and reads and writes straight from the buffer; loading a large
NPY file without MPI no longer takes minutes and many times the memory of
the data
