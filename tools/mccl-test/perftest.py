"""
直接运行此脚本，等待打印结果即可
"""

import argparse
import json
import logging
import os
import subprocess
from datetime import datetime
from tabulate import tabulate


path = os.path.dirname(os.path.abspath(__file__))
build_path = f"{path}/build"
primitives = [
    "all_reduce",  # all_reduce 置顶，其他按字母序
    "all_gather",
    "alltoall",
    "broadcast",
    "gather",
    # "hypercube",
    "reduce",
    "reduce_scatter",
    "scatter",
    "sendrecv",
]


def generate_log_file(args):
    arch = args.arch
    enable_mpi = args.enable_mpi
    rep_file = args.rep
    a_tag = f"_mp{arch}_"
    m_tag = f"_mpi_" if enable_mpi else ""
    t_tag = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    final_log = f"{path}/{rep_file}{m_tag}{a_tag}{t_tag}.log"
    # 配置日志记录器
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s :\n%(message)s\n",
        handlers=[
            logging.FileHandler(final_log),  # 写入日志文件
            logging.StreamHandler(),  # 输出到屏幕
        ],
    )


def generate_cmd_list(protos, buffsize=-1):
    # 设置环境变量
    os.environ["MCCL_CHECK_POINTERS"] = "0"
    os.environ["MCCL_ALGOS"] = "1"

    if buffsize > 0:
        os.environ["MCCL_BUFFSIZE"] = str(buffsize)
    elif "MCCL_BUFFSIZE" in os.environ:
        del os.environ["MCCL_BUFFSIZE"]

    if protos == 2:
        min_size = "8M"
        max_size = "8G"
        os.environ["MCCL_PROTOS"] = "2"
    if protos == 0:
        min_size = "4"
        max_size = "8K"
        os.environ["MCCL_PROTOS"] = "0"
    result = subprocess.run(
        "echo MCCL_PROTOS=$MCCL_PROTOS",
        shell=True,
        capture_output=True,
        text=True,
        check=True,
    )
    env_vars = os.environ.copy()
    logging.info(json.dumps(env_vars, indent=4))

    cmd_list = []  # 包含所有要执行的 Shell 指令
    for primitive in primitives:
        cmd = f"{build_path}/{primitive}_perf -b {min_size} -e {max_size} -f 2 -t 8"
        cmd_list.append(cmd)
    return cmd_list


# 定义一个函数来解析表格数据
def parse_table(output):
    lines = output.strip().split("\n")
    # 找到表格的起始行
    start_index = None
    for i, line in enumerate(lines):
        if line.startswith("#       size         count"):
            start_index = i + 2
            break
    if start_index is None:
        raise ValueError("无法找到表格起始行")
    # 提取表格数据
    table_data = []
    for line in lines[start_index:]:
        if line.startswith("#"):
            break
        table_data.append(line.split())
    # 转换为二维列表
    table = [
        [int(row[0]), float(row[-8]), float(row[-6]), float(row[-4]), float(row[-2])]
        for row in table_data
    ]
    return table


# 批量运行 Shell 指令并解析输出
def run_shell(cmd_list):
    table_data_dict = dict()
    for cmd, primitive in zip(cmd_list, primitives):
        try:
            # 执行 Shell 指令并捕获输出
            logging.info(f"Command: {cmd}")
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, check=True
            )
            stdout = result.stdout
            logging.info(stdout)
            # 解析表格数据
            table = parse_table(stdout)
            table_data_dict[primitive] = table
        except subprocess.CalledProcessError as e:
            logging.error(f"Command failed: {cmd}")
            logging.error(e.stderr)
        except ValueError as e:
            logging.error(f"Error parsing output for command: {cmd}")
            logging.error(e)
        except Exception as e:
            logging.error(e)
    return table_data_dict


# 使用 tabulate 打印 latency 表格
def print_latency_table(table_data):
    # 创建表头与表格数据
    headers = ["primitive", "min(us)", "128B(us)", "1KB(us)"]
    table = []
    for key, values in table_data.items():
        table_row = ["-"] * len(headers)
        table_row[0] = key
        min_flag = True
        for row in values:
            if row[3] and row[0] and min_flag:
                table_row[1] = str(row[3]) + f"({row[0]}B)"
                min_flag = False
            if row[3] and row[0] == 128:
                table_row[2] = row[3]
            if row[3] and row[0] == 1024:
                table_row[3] = row[3]
        table.append(table_row)
    output_table = tabulate(table, headers=headers, tablefmt="fancy_grid")
    logging.info(output_table)


# 使用 tabulate 打印 bandwidth 表格
def print_bandwidth_table(table_data):
    # 创建表头与表格数据
    headers = ["primitive", "128MB(GB/s)", "256MB(GB/s)", "1GB(GB/s)", "8GB(GB/s)"]
    table = []
    for key, values in table_data.items():
        table_row = ["-"] * len(headers)
        table_row[0] = key
        for row in values:
            if row[3] and row[0] == 128 << 20:
                table_row[1] = row[2]
            if row[3] and row[0] == 256 << 20:
                table_row[2] = row[2]
            if row[3] and row[0] == 1 << 30:
                table_row[3] = row[2]
            if row[3] and row[0] == 8 << 30:
                table_row[4] = row[2]
        table.append(table_row)
    output_table = tabulate(table, headers=headers, tablefmt="fancy_grid")
    logging.info(output_table)


def process(args):
    try:
        generate_log_file(args)
        protos = args.protos
        if protos == 0:
            cmd_list = generate_cmd_list(0)
            table_data = run_shell(cmd_list)
            print_latency_table(table_data)
        if protos == 2:
            cmd_list = generate_cmd_list(2)
            table_data = run_shell(cmd_list)
            print_bandwidth_table(table_data)
        if protos == -1:
            cmd_list = generate_cmd_list(0)
            table_data = run_shell(cmd_list)
            print_latency_table(table_data)
            cmd_list = generate_cmd_list(0, buffsize=(20 << 20))
            table_data = run_shell(cmd_list)
            print_latency_table(table_data)
            cmd_list = generate_cmd_list(2)
            table_data = run_shell(cmd_list)
            print_bandwidth_table(table_data)
            cmd_list = generate_cmd_list(2, buffsize=(20 << 20))
            table_data = run_shell(cmd_list)
            print_bandwidth_table(table_data)
        logging.info("Test ended successfully.")
    except Exception as e:
        logging.error("Test not completed:")
        logging.error(e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="mccl_test",
        description="mccl test build run script",
    )
    parser.add_argument(
        "-a",
        "--arch",
        type=int,
        default=22,
        choices=[10, 21, 22, 31],
        help="offload-arch: 10:SUDI, 21:QY, 22:QY2, 31:PH",
    )
    parser.add_argument("--enable_mpi", action="store_true", help="enable with mpi")
    parser.add_argument("--rep", type=str, default="mccl_test", help="output report")
    parser.add_argument(
        "-p",
        "--protos",
        type=int,
        default=-1,
        choices=[0, 2],
        help="PROTOS: 0:LL, 1:LL128(unsupported), 2:SIMPLE",
    )
    args = parser.parse_args()

    process(args)
