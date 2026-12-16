# 40 mm 时间条件 PPO 微调与对照

本机 IsaacLab，种子 37，12 个环境，四组各三行。B6 使用原网络，B7 使用独立时间编码器，均为零偏置。B8、B9 分别加载[行为克隆实验](../go2_bc_2026-12-16/README.md)的原网络和时间编码器。各组 critic 和探索标准差同初始化。完整回合采样，每行至少 80 个 4 Hz 步后运行到回合结束。全部组使用周期优势和逐步残差优势，允许 PPO 调整步幅及 CoM 残差。Adam 0.0003，每轮四个 epoch。训练约 211 分钟，不含独立复评。

## 单轮验收

微调前及第 1 轮独立进程复评，跨进程局部初态容差 2e-6。B8、B9 六个微调后回合全保留两周期动作并到位停稳，最大终点误差 0.49 mm 以内。四组各 14 次周期决策、7 个回合。解析分类梯度校验、动作归属、概率比、负梯度与实际分类权重位移内积及重载检查通过。B6 至 B9 的最大分类概率变化依次为 0.890、0.845、0.0346、0.00479 个百分点。第 1 轮计入总轮次。门槛通过后从该轮恢复模型、优化器、动作随机流和回合编号，新建仿真，继续第 2 至 12 轮。首批数据见 gate_batch.pt。

## 结果

|组别|样本|周期事件|训练成功回合|末轮慢、中、快实测秒|时间 MAE 秒|
|---|---:|---:|---:|---|---:|
|B6|3979|174|87/87|6.25 / 6.25 / 6.25|4.343|
|B7|3955|174|87/87|6.25 / 6.25 / 6.25|4.343|
|B8|3831|168|84/84|16 / 9.75 / 6.25|0.370|
|B9|3840|168|84/84|16 / 9.75 / 6.25|0.370|

0、1、4、8、12 轮独立进程关闭采样，共 60/60 回合通过物理检查。成功且未超时，稳定至少 50 tick，四足最低载荷大于 5 N，终点误差不超过 4 mm，支撑漂移不超过 10 mm。B8/B9 五次复评都执行慢指令两次中档 crawl、中指令快档 trot 转 crawl、快指令两次中档 trot。B6/B7 第 1、4、8 轮三档均为 6 秒。第 12 轮 B7 快指令第二周期换快档，计时分辨率 0.25 秒，三档用时仍相同。

B8 第 4、5、6 轮分类输出权重净变化与初始负梯度内积小于零，首步解析梯度校验通过，不能从四次 Adam 优化后的总位移推断单步梯度错误。按每次实际采样时的分布，B8 非最大概率步态 0/168，非最大概率周期档 1/168，B9 两项均 0/168。两组留出教师动作最低分类概率从 98.743%、99.897% 变为 98.909%、99.924%。保持教师能力的证据较强，超越教师、独立编码器提升在线表现、跨距离泛化均未得到验证。仅一个种子，按更新轮数匹配，采样数略有不同。

[完整统计](summary.json) · [首轮动作与优势](update_1.json) · [第 12 轮闭环](eval_12.json)

## 复现

在已配置 IsaacLab 的项目根目录运行。使用新目录，先复评 0 轮，再训练一次并复评，最后累计 12 轮。仅核查归档时把 $d 设为本目录执行最后一行。

~~~powershell
$d="logs/b1b4/bc_ppo_$(Get-Date -Format yyyyMMdd_HHmmss)"
function Invoke-CreditTrial($name,$file,$options){
 python -u scripts/train_go2_credit.py --finetune --headless --device cuda:0 --output $d @options *> "$d.$name.log"
 Get-Content "$d.$name.log" -Tail 5
 if (!(Test-Path "$d/$file")) {throw "Incomplete $name"}
}
Invoke-CreditTrial pre eval_0.json @('--evaluate','0')
Invoke-CreditTrial first update_1.json @('--updates','1')
Invoke-CreditTrial post eval_1.json @('--evaluate','1')
Invoke-CreditTrial train update_12.json @('--updates','12')
foreach($i in 4,8,12){Invoke-CreditTrial "eval$i" "eval_$i.json" @('--evaluate',"$i")}
python scripts/report_go2_finetune.py $d
~~~
