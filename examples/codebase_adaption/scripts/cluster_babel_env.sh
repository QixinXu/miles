# babel 集群路径集(2026-08-25)。wrapper 在设好 CODEBASE_RUN_ID 之后 source 本文件。
#
# 与 cluster_orchard_env.sh 平行:同一份 scaffold 在两个集群上跑,**科学配置一个字节不动**,
# 集群差异全部收敛在这一个文件里。对照关系见 notes/DEPLOY_NEW_CLUSTER.md §4.1。
#
# 所有变量都用 ${VAR:-默认} —— wrapper 里先 export 的值胜出,与 orchard 版语义一致。
# 路径已在 babel-v5-16(A100, 2003G)上逐条 stat 核实存在(2026-08-25)。

# 训练/评测容器。与 orchard 是同一个镜像(docker://radixark/miles:dev-202606081341),文件名相同。
export CODEBASE_MILES_SIF="${CODEBASE_MILES_SIF:-/data/user_data/qixinx/images/miles_dev-202606081341.sif}"

export CLBENCH_ROOT="${CLBENCH_ROOT:-/home/qixinx/continual-learning-bench}"

# SWE-smith 题目容器,53 个(一仓一个)。注意**不是** run_codebase_adaption_*.sh 里那个默认值
# (/data/user_data/qixinx/clbench/sifs —— 那是 swecl 240 题池的旧库)。
export CLBENCH_SIF_DIR="${CLBENCH_SIF_DIR:-/data/group_data/rl/yuxiaoq/qixinx/swesmith_sifs}"

export CODEBASE_HF_CKPT="${CODEBASE_HF_CKPT:-/data/user_data/qixinx/Qwen3.5-4B}"
# babel 上 torch_dist 是持久化的,不需要 orchard 那步 ensure_torch_dist_local.sh。
export CODEBASE_TORCH_DIST="${CODEBASE_TORCH_DIST:-/data/user_data/qixinx/Qwen3.5-4B_torch_dist}"

# ckpt 落点:group data(12T 池)。orchard 放节点本地 /tmp 是因为它没有共享大盘;
# babel 有,放共享盘续训才不依赖同一个节点。
if [ -n "${CODEBASE_RUN_ID:-}" ]; then
  export CODEBASE_SAVE_DIR="${CODEBASE_SAVE_DIR:-/data/group_data/rl/yuxiaoq/qixinx/codebase_adaption_runs/${CODEBASE_RUN_ID}/ckpt}"
fi

# 节点本地盘:babel 有 /scratch(v5-16 上 6.5T)。orchard 无 /scratch,用 /tmp。
export CODEBASE_SCR="${CODEBASE_SCR:-/scratch/qixinx}"

# 不设 CODEBASE_PYDEPS —— run_codebase_adaption_*.sh 的默认值
# (/data/user_data/qixinx/miles_pydeps/codebase_py312_clean)本来就是 babel 路径。
#
# 不设 CODEBASE_CMD_MEM_LIMIT_KB / CODEBASE_GRADE_MEM_LIMIT_KB(用户裁决 2026-08-25):
#   那两个 ulimit -v 是为 755G 的 rl 节点扛 astroid 判分内存炸弹加的,会让 agent 看到
#   MemoryError —— **模型可见的反馈就与 flame 不同了**。本轮用 A100 节点(2003G),不需要。
#   若后续换回小内存节点再按需加,并记明从哪一步开始与 flame 不一致。
