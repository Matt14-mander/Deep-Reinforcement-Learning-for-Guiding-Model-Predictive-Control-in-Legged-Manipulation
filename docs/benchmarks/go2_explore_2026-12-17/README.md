# Go2 行为克隆后的离散探索对照

本机 IsaacLab PhysX，固定 40 mm，两周期，种子 37。四组复用同一[时间编码器行为克隆模型](../go2_bc_2026-12-16/README.md)，从相同 critic 和连续动作方差开始，训练完整回合 PPO 12 轮。每轮 3 行各采至少 80 步并等到回合结束，训练合计 110.8 分钟，不含复评。各组共用随机流初始种子，不能视为独立重复。

## 设计

以[前次 B9](../go2_finetune_2026-12-17/gate_batch.pt)的 14 个有效事件为校准状态。两分类头 logits 除以温度，联合采到至少一项非最大概率动作的期望比例在 T=1、2、2.5、3、3.5、4、5 时分别为 0.06%、3.35%、7.51%、12.69%、18.19%、23.55%、33.07%。选 T=3 作中等探索。采样和 PPO 概率比用同一温度，保留原连续分布。B11 对事件平均分类熵加 0.01 奖励。B12 加入 0.1 倍冻结教师到当前策略的两头 KL 散度软惩罚，双方均用 T=3。所有组的正则只作用于实际决策事件。每行的探索计数按采样时本策略的最高概率动作计算，两头同时变化只计一次。

|组别|方法|步态变化|档位变化|任一变化|训练回合|采样时计时 MAE 秒|
|---|---|---:|---:|---:|---:|---:|
|B9|基线|0|0|0/168|84|0.413|
|B10|T=3|9|21|30/164|82|0.827|
|B11|熵正则|0|0|0/168|84|0.413|
|B12|T=3 和 KL|9|21|30/164|82|0.835|

B11 按逐次分布累计期望探索次数 0.162，B9 为 0.090。零次实测不能排除概率变化。第 12 轮在固定的 12 个留出示范状态上，以统一 T=3 计算教师到学生的平均 KL，B10 为 0.002204，B12 为 0.000862。单种子下更接近教师，尚未显示计时优势。

## 复评

第 0、1、4、8、12 轮关闭采样，原始 15.333、10、6.444 秒指令均执行 C1C1、T2C2、T1T1，实测 16、9.75、6.25 秒，MAE 0.370 秒。第 0 和 12 轮另测训练未见时间指令。所有组结果相同，MAE 1.667 秒。C 和 T 分别是 crawl 和 trot，0、1、2 表示慢、中、快周期。

|新指令秒|两次复评动作|实测秒|[历史配对实验](../go2_credit_2026-12-16/physical.csv)中同用时可行组合（对应目标）|
|---|---|---:|---|
|13.75|C1T1|11|C2C2|
|11|T2C2|9.75|T1C1|
|7.25|T1T1|6.25|T0T0|

330 个训练回合和 84 个复评回合均通过物理检查。复评最大终点误差 0.571 mm，最大漂移 5.182 mm。新指令取自历史零步幅输入的可行用时，仅用于检验迁移，未在本轮重新执行这些规则动作。单距离、单种子、固定时间集合，不能推断扩大探索后必然提升泛化。下一步可随机化训练时间并另留未见指令，用相同训练预算比较冻结教师与微调策略。

[逐轮统计](summary.json) · [首轮更新](update_1.json) · [新指令末轮复评](novel_eval_12.json)

## 本机复现

配置好项目依赖的 IsaacLab PowerShell 环境，仓库根目录运行。仅复核归档时把 $d 设为本目录并运行最后一行。

~~~powershell
$d="logs/b1b4/explore_$(Get-Date -Format yyyyMMdd_HHmmss)"
function Invoke-ExploreTrial($name,$file,$options){
 python -u scripts/train_go2_credit.py --explore --headless --device cuda:0 --output $d @options *> "$d.$name.log"
 Get-Content "$d.$name.log" -Tail 4
 if (!(Test-Path "$d/$file")) {throw "Incomplete $name"}
}
Invoke-ExploreTrial pre eval_0.json @('--evaluate','0')
Invoke-ExploreTrial first update_1.json @('--updates','1')
Invoke-ExploreTrial post eval_1.json @('--evaluate','1')
Invoke-ExploreTrial train update_12.json @('--updates','12')
foreach($i in 4,8,12){Invoke-ExploreTrial "eval$i" "eval_$i.json" @('--evaluate',"$i")}
foreach($i in 0,12){Invoke-ExploreTrial "novel$i" "novel_eval_$i.json" @('--evaluate',"$i",'--novel')}
python scripts/report_go2_explore.py $d
~~~
