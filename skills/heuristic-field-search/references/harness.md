# 可复用的场评测脚手架

适用于 800×800、白底、带位姿 RGBA、NumPy 单文件、零等值面、Cycles 8 samples 的 NeRF Synthetic 对照。体渲染、条件输入、不同相机模型和不同分辨率另建协议。其他任务可以只复用统计和盲提案流程。脚本不会租机器、启动外部模型或替你定义训练器。只在获准的隔离环境中执行已审查的候选。AST 检查不提供沙箱。

## 从空目录开始

给 S 指定技能目录。在训练机上建一个新目录，模型名字和文件上限写在 entrants.json 里。默认 train、val、test 为 100、100、200 张。已反复看过的基准用 replay。只有实际未使用过的留出集才标 fresh。不同数量可用 --counts 显式传入。

```sh
python "$S/scripts/harness.py" run1 --scene chair --caps 5000 10000 30000 --history replay
cd run1
```

每个候选实现 models/名称/world.py，允许独立训练器。脚本不限定几何族。固定公共接口如下。

| 接口 | 约定 |
|---|---|
| N, grid() | N 为三轴间隔数。grid 输出形状 N+1，内部正，零为表面 |
| pos(v) | 网格浮点索引 [n,3] 到世界坐标 |
| values(v) | 依次返回标量 [n]、底色 [n,3]、方向系数 [n,k] |
| color(C,D,d) | d 为从相机指向原点的单位向量。输出 [n,3]，各值在 [0,1] |
| P(x,y,z,a,b) | 世界点、方位角、极角（弧度），返回同一场的标量及 RGB |

```json
{
  "one":{"family":"A","cap_B":5000,"probe_id":"surface-2k-seed17","point_error":0.03},
  "two":{"family":"B","cap_B":5000,"probe_id":"surface-2k-seed17","point_error":0.05}
}
```

上面两个点误差是格式示意。可省略，不能伪造。只有完全相同的采样域、目标、种子、步数与指标才能共用 probe_id。建议同时记录作者、规则、变换开关、训练步数、GPU 秒数、初始化、例外及超参数。额外字段会保存在 plan.lock.json。拟合和开发期间只放 data/train/transforms_train.json 与 data/train/train/r_0.png 等训练文件。不要把整个数据目录挂进去。

```sh
python run.py preview one --ids 0,13,26,39
python run.py preview two --ids 0,13,26,39
python run.py screen entrants.json --ids 0,13,26,39
python run.py check entrants.json
python run.py freeze entrants.json
python run.py verify
# 此时才提供 data/val/transforms_val.json 与 data/val/val/
python run.py val
python run.py report
python run.py lock
# 此时才提供 data/test/transforms_test.json 与 data/test/test/
python run.py test
python run.py pair test one two
python run.py report --test
```

check、freeze 和 verify 仅需 Python 3.11 标准库，可跳过预览直接离线检查。check 只读，freeze 写锁，verify 复核已冻结的文件和引擎。默认提示缺档和重复文件，做独立的逐档对照时在 check 和 freeze 后都加 --strict，要求每族每档有独立候选。上面的两份示例只覆盖 5 kB，使用严格模式时请补足其他档位。静态接口检查仅识别顶层函数、lambda 和 N 赋值，数值正确性要等到执行阶段。

预览和 screen 可在训练时反复使用，文件改变后重跑预览。screen.json 标出点误差和整图排序相反的候选。代理分只能分配训练预算。正式 freeze 检查字节、依赖、文件签名和参赛表，此后所有登记的对照均要跑完。val 和 test 可按名字拆开并在独立进程中恢复。每个程序比较 512 个点的批量和单点接口。每张图都保留分数及参考图、预测图哈希。协议检查不能证明训练器从未访问评测数据，隔离仍需由执行者落实。

validation-choice.json 按验证分为每个 family 和全部候选（*）各选一条前沿。可以向高预算复用小文件。并列先比字节，再按名称。frontier.csv 把测试分接到验证集选择上。保留原始 val.csv 与 test.csv，避免隐藏没入选的对照。ladder.py 的 --test 只接受验证赢家的子集，不要把全量对照表直接传给它。

## 从结果推回下一轮

先问点查询与整图是否同向。若排序反转，检查轮廓带、前景内部、背景泄漏、视角相关误差。每档分别判定哪类状态值得保存，不能用中档赢家一票淘汰其他档位。把没有花完的预算和实际训练成本列出。程序缩小后如果画质也下降，单独报告两者。

只有点误差改善时，可以保留一份早期失败程序做对照。看到新结构确有依赖时，再把它占用的字节还给旧方案重训。探索新场时可继续用这个接口，保持原场封存。测试后新提出的假设回到训练流程，不能把已看过的测试图当作新留出集。
