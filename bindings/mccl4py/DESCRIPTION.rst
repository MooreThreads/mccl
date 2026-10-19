*****************************************************
mccl4py: Pythonic MCCL Communication for GPU Clusters
*****************************************************

``mccl4py`` provides Python bindings for Moore Threads Collective
Communications Library (MCCL). It includes low-level Cython bindings and a
Python API surface for MCCL communication primitives on MUSA.

Installation
============

Build from source against an existing MCCL build and MUSA toolkit:

.. code-block:: bash

   export MUSA_HOME=/usr/local/musa-5.1.0
   export MCCL_HOME=/path/to/mccl/build
   export LD_LIBRARY_PATH=$MCCL_HOME/lib:$MUSA_HOME/lib:$LD_LIBRARY_PATH
   python setup.py build_ext --inplace
