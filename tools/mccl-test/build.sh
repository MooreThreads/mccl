MPI_HOME=/path_to_MPI

CCL_HOME=/path_to_mccl

export LD_LIBRARY_PATH=${MPI_HOME}/lib:${CCL_HOME}/lib:/usr/local/musa/lib
echo "export LD_LIBRARY_PATH=${MPI_HOME}/lib:${CCL_HOME}/lib:/usr/local/musa/lib"


# GRAPH=""
GRAPH="MUSA_GRAPH=1"

DEBUG=""
# DEBUG="DEBUG=1"

# build without MPI
# make MUSA_HOME=/usr/local/musa MCCL_HOME=${CCL_HOME} GENCODE="--cuda-gpu-arch=mp_22"

# build with MPI
make MPI=1 MPI_HOME=${MPI_HOME} MUSA_HOME=/usr/local/musa MCCL_HOME=${CCL_HOME} GENCODE="--cuda-gpu-arch=mp_22" ${GRAPH} ${DEBUG}
