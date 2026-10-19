import re
import pandas as pd
import subprocess
import argparse
import logging
import os
import json
from datetime import datetime
from tabulate import tabulate

logging.basicConfig(
    level=logging.INFO,  # set global level INFO
    # format="%(asctime)s - %(levelname)s - %(message)s"
)

class CmdError(Exception):
    pass


def run_cmd(cmd="ls -alh", env={}):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if not env:
        env = os.environ.copy()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,  #  CalledProcessError
            # shell=True,
            env=env,
            cwd=current_dir,
        )
        if 0 != result.returncode or "error" in result.stderr:
            error = f"error {result.stderr}"
            logging.error(error)
            raise CmdError(error)
            # exit(1)
        else:
            logging.info(f"subprocess {cmd}\n{result.stdout}")
            return result.stdout

    except subprocess.CalledProcessError as e:
        error = f"subprocess failed [{e.returncode}]:\n{e.stdout}\n{e.stderr}"
        logging.error(error)
        raise CmdError(error)
        # exit(1)

    except Exception as e:
        error = f"unknown error: {str(e)}\n"
        logging.error(error)
        raise CmdError(error)
        # exit(1)


def build(args):
    with_mpi = f"MPI=1 MPI_HOME={args.mpi}" if args.enable_mpi else ""
    with_graph = f"MUSA_GRAPH=1" if True else ""
    arch = f'GENCODE="--cuda-gpu-arch=mp_{args.arch}"'
    cmd = f"make {with_mpi}  MCCL_HOME={args.mccl} MUSA_HOME=/usr/local/musa {arch} {with_graph}"
    print(cmd)
    ret = run_cmd(cmd.split())
    # print(ret)
    print("build passed")


def process(args):
    path = os.path.dirname(os.path.abspath(__file__))
    arch = args.arch
    rep_file = args.rep
    mpi_path = args.mpi
    mccl_path = args.mccl
    ngpus = args.ngpus
    graphs = args.graph
    protos = args.protos
    enable_mpi = args.enable_mpi
    enable_graph = graphs > 0
    dtype = [
        "int8",
        "uint8",
        "uint32",
        "int64",
        "uint64",
        "half",
        "float",
    ]
    ops = [
        "sum",
        "prod",
        "min",
        "max",
        "avg",
    ]
    primitives = [
        "all_gather",
        "all_reduce",
        "alltoall",
        "broadcast",
        "gather",
        "hypercube",
        "reduce",
        "reduce_scatter",
        "scatter",
        "sendrecv",
    ]

    cmd_list = []
    build_path = f"{path}/build"
    min_size = 4
    max_size = 32
    stepfactor = 2
    # ngpus = 8
    for p in primitives[:]:
        for d in dtype[-1:]:
            for o in ops[:1]:
                if enable_mpi:
                    cmd = f"{mpi_path}/bin/mpirun -n {ngpus} {build_path}/{p}_perf -b {min_size}M -e {max_size}M -f {stepfactor} -t 1 -g 1 -d {d} -o {o}"
                else:
                    # cmd = f"{build_path}/{p}_perf -b {min_size}M -e {max_size}M -f {stepfactor} -g 1 -t {ngpus} -d {d} -o {o}"
                    cmd = f"{build_path}/{p}_perf -b {min_size}M -e {max_size}M -f {stepfactor} -g {ngpus} -d {d} -o {o}"
                print(cmd)
                cmd_list.append(cmd)
                if enable_graph:
                    cmd += f" -G {graphs}"
                    print(cmd)
                    cmd_list.append(cmd)

    # env setting
    env_vars = os.environ.copy()
    LD_LIBRARY_PATH = f"{mpi_path}/lib:{mccl_path}/lib:/usr/local/musa/lib"
    print(f"LD_LIBRARY_PATH={LD_LIBRARY_PATH}")
    env_vars["LD_LIBRARY_PATH"] = LD_LIBRARY_PATH
    if -1 != protos:
        MCCL_PROTOS = f"{protos}"
        print(f"MCCL_PROTOS={MCCL_PROTOS}")
        env_vars["MCCL_PROTOS"] = MCCL_PROTOS
    # env_vars["MUSA_VISIBLE_DEVICES"] = f"0,1,2,3,4,5,6,7"
    # print(env_vars)
    # run_cmd("bash -c 'ulimit -n 65536".split())

    reps = []
    logs = []
    logs.append(json.dumps(env_vars, indent=4))
    logs.append("\n" + "=" * 60 + "\n" * 6)
    for i in range(len(cmd_list)):
        try:
            ret = run_cmd(cmd_list[i].split(), env_vars)
            logs.append(cmd_list[i])
            logs.append(ret)
            reps.append([cmd_list[i], "Pass"])
        except CmdError as e:
            reps.append([cmd_list[i], "Fail"])
        if 0 == (i + 1) % 2 and enable_graph:
            logs.append("\n" + "=" * 60 + "\n" * 6)

    # g_tag = f"with_graph" if enable_graph else ""
    # p_tag = f"_default_" if -1 == protos else f"_protos{protos}_"
    a_tag = f"_mp{arch}_"
    m_tag = f"_mpi_" if enable_mpi else ""
    t_tag = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    final_log = f"{path}/{rep_file}{m_tag}{a_tag}{t_tag}.log"
    reps_tab = tabulate(reps, headers=["Cmd", "Status"], tablefmt="fancy_grid")
    print(reps_tab)
    with open(final_log, "w") as file:
        file.write("\n".join(logs))
        file.write(reps_tab)

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="mccl_test",
        description="mccl test build run script",
    )
    parser.add_argument("-b", "--build", action="store_true", help="build mccl test")
    parser.add_argument("-r", "--run", action="store_true", help="run mccl test")
    parser.add_argument("--enable_mpi", action="store_true", help="enable with mpi")
    # enable graph in default after musa_release_4.0.0
    # parser.add_argument("--enable_graph", action="store_true", help="enable graph feat")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show details info"
    )
    parser.add_argument(
        "-a",
        "--arch",
        type=int,
        default=22,
        choices=[10, 21, 22, 31],
        help="offload-arch: 10:SUDI, 21:QY, 22:QY2, 31:PH",
    )
    parser.add_argument(
        "-p",
        "--protos",
        type=int,
        default=-1,
        choices=[0, 2],
        help="PROTOS: 0:LL, 1:LL128(unsupported), 2:SIMPLE",
    )
    parser.add_argument("-g", "--ngpus", type=int, default=2, help="gpus per thread")
    parser.add_argument("-G", "--graph", type=int, default=0, help="num graph launches")
    parser.add_argument("--rep", type=str, default="mccl_test", help="output report")
    parser.add_argument(
        "-c",
        "--mccl",
        type=str,
        default="/data/env/mccl/mccl_graph",
        help="ccl root path",
    )
    parser.add_argument(
        "-m",
        "--mpi",
        type=str,
        default="/data/env/mpi/openmpi-4.1.7a1",
        help="mpi root path",
    )

    args = parser.parse_args()

    if args.build:
        build(args)

    if args.run:
        process(args)
