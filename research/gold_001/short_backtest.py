"""GOLD-001-SHORT: frozen-rule long/short tests with restricted sale proceeds."""
from __future__ import annotations
import hashlib
import html
import json
import os
from pathlib import Path
import sys
from dataclasses import dataclass
import numpy as np
import pandas as pd
from backtest import load_inputs, make_signals, target_weights, rebalance, bootstrap_sharpe_difference

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"short_results"
NAMES={
    "buy_hold":"买入持有",
    "long_only":"原动量＋波动率，只做多",
    "symmetric":"对称多空，6＋12月超额动量",
    "symmetric_long_control":"对称规则的匹配多头对照",
    "strict_short_half":"原多头＋严格空头，半风险",
    "strict_short_half_fed":"严格半风险空头＋利率确认",
    "strict_short_full_diagnostic":"严格空头，全风险（诊断）",
    "short_only_half_diagnostic":"严格半风险空头单独运行（诊断）",
    "video_long_only":"视频只做多，参考",
}
STRATEGIES=list(NAMES)
PNL=["long_price","short_price","cash_interest","borrow_cost","long_trade_cost","short_trade_cost"]


def short_targets(s,name):
    v=.15/s.vol.where(s.vol>0)
    long=(s.M*v).clip(0,1)
    both_negative=(s.gold_6<0)&(s.gold_12<0)
    valid=s.gold_6.notna()&s.gold_12.notna()&s.M.notna()&s.vol.gt(0)
    # Preserve true zero momentum as neutral, rather than mapping a tie to short.
    direction=(np.sign(s.gold_6-s.cash_6)+np.sign(s.gold_12-s.cash_12))/2
    symmetric=(direction*v).clip(-1,1)
    conservative=long.where(long>0,(-.5*v).clip(lower=-.5).where(both_negative,0)).where(valid)
    if name=="buy_hold":
        return pd.Series(1.,index=s.index)
    if name=="long_only":
        return long
    if name=="video_long_only":
        return target_weights(s,"full_video")
    if name=="symmetric":
        return symmetric.where(valid)
    if name=="symmetric_long_control":
        return symmetric.clip(lower=0).where(valid)
    if name=="strict_short_half":
        return conservative
    if name=="strict_short_half_fed":
        return conservative.where((conservative>=0)|(s.F==0),0).where(valid&s.F.notna())
    if name=="strict_short_full_diagnostic":
        return long.where(long>0,(-v).clip(lower=-1).where(both_negative,0)).where(valid)
    if name=="short_only_half_diagnostic":
        return conservative.clip(upper=0)
    raise KeyError(name)


@dataclass(frozen=True)
class CostScenario:
    name:str="base_borrow_1pct_no_rebate"
    borrow_annual:float=.01
    transaction_bps:float=5
    restricted_multiple:float=1.02
    restricted_mode:str="zero"
    free_cash_spread:float=0
    maintenance_ratio:float=.5
    financing_spread:float=.02


@dataclass
class ShortRun:
    daily:pd.DataFrame
    monthly:pd.Series
    trades:pd.DataFrame
    metrics:dict


def simulate_short(prices,rf,targets,signal_dates,start,end,scenario=CostScenario(),buy_hold=False):
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    base_date=prices.index[prices.index<start][-1]
    p=prices.loc[base_date:end]
    dates=p.index
    periods=dates[1:].to_period("M")
    observations=pd.Series(periods).value_counts().reindex(periods).to_numpy()
    month_rf=rf.reindex(periods).to_numpy()
    assert np.isfinite(month_rf).all()
    factors=np.power(1+month_rf,1/observations)
    free_factors=factors if scenario.free_cash_spread==0 else np.maximum(1.,factors*np.exp(-scenario.free_cash_spread/(12*observations)))
    if scenario.restricted_mode=="zero":
        restricted_factors=np.ones(len(factors))
    elif scenario.restricted_mode=="rf_minus_50bps":
        restricted_factors=np.maximum(1.,factors*np.exp(-.005/(12*observations)))
    elif scenario.restricted_mode=="full_rf":
        restricted_factors=factors
    else:
        raise ValueError(scenario.restricted_mode)
    assert p.loc[start:end].groupby(p.loc[start:end].index.to_period("M")).size().min()>=15
    schedule={}
    for key,value in targets.items():
        date=pd.Timestamp(signal_dates.loc[key])
        if key.to_period("M")<base_date.to_period("M") or date>=end:
            continue
        if not np.isfinite(value):
            raise ValueError(f"Missing target at {key}")
        pos=1 if key.to_period("M")==base_date.to_period("M") else int(dates.searchsorted(date,side="right"))
        if pos<len(dates):
            assert dates[pos]>date
            schedule[pos]=(float(value),date)
    if buy_hold:
        schedule={1:(1.,base_date)}
    assert 1 in schedule
    columns=["nav","exposure_before","exposure_pretrade","exposure_after","turnover","restricted_cash","free_cash",*PNL]
    values=np.zeros((len(dates),len(columns)))
    col={name:j for j,name in enumerate(columns)}
    values[0,col["nav"]]=1
    gold,cash=0.,1.
    records=[]
    margin_calls=0
    quotes=p.to_numpy()
    rate=scenario.transaction_bps/10000

    def trade(i,target,date,reason):
        nonlocal gold,cash
        nav_before=gold+cash
        old_gold=gold
        gold,cash,traded,paid=rebalance(gold,cash,target,rate)
        long_changed=abs(max(gold,0)-max(old_gold,0))
        short_changed=abs(min(gold,0)-min(old_gold,0))
        if traded>1e-15:
            values[i,col["long_trade_cost"]]+=paid*long_changed/traded
            values[i,col["short_trade_cost"]]+=paid*short_changed/traded
        else:
            assert abs(paid)<1e-12
        values[i,col["turnover"]]+=traded/nav_before
        records.append(dict(execution_date=dates[i],signal_date=date,reason=reason,target=target,
                            weight_before=old_gold/nav_before,turnover=traded/nav_before,
                            long_notional_changed=long_changed,short_notional_changed=short_changed,
                            cost=paid,nav_before=nav_before,nav_after=gold+cash))

    for i in range(1,len(dates)):
        previous_nav=gold+cash
        assert previous_nav>0
        values[i,col["exposure_before"]]=gold/previous_nav
        days=(dates[i]-dates[i-1]).days
        short_mark=max(-gold,0)
        restricted=min(max(cash,0),scenario.restricted_multiple*short_mark)
        free=cash-restricted
        values[i,col["restricted_cash"]]=restricted
        values[i,col["free_cash"]]=free
        factor=quotes[i]/quotes[i-1]
        lp=max(gold,0)*(factor-1)
        sp=min(gold,0)*(factor-1)
        if free>=0:
            interest=free*(free_factors[i-1]-1)
        else:
            interest=free*(factors[i-1]*np.exp(scenario.financing_spread*days/365.25)-1)
        interest+=restricted*(restricted_factors[i-1]-1)
        borrowing=short_mark*scenario.borrow_annual*days/365.25
        gold*=factor
        cash+=interest-borrowing
        values[i,col["long_price"]]=lp
        values[i,col["short_price"]]=sp
        values[i,col["cash_interest"]]=interest
        values[i,col["borrow_cost"]]=borrowing
        nav_before_trade=gold+cash
        assert nav_before_trade>0,"Insolvent portfolio"
        values[i,col["exposure_pretrade"]]=gold/nav_before_trade
        margin_breach=gold<0 and nav_before_trade<scenario.maintenance_ratio*abs(gold)
        if margin_breach:
            trade(i,0.,pd.NaT,"modeled_margin_cover")
            margin_calls+=1
        elif i in schedule:
            target,source_date=schedule[i]
            trade(i,target,source_date,"monthly_signal")
        if i==len(dates)-1:
            trade(i,0.,pd.NaT,"terminal_liquidation")
        nav=gold+cash
        values[i,col["exposure_after"]]=gold/nav
        values[i,col["nav"]]=nav
        pnl=lp+sp+interest-borrowing-values[i,col["long_trade_cost"]]-values[i,col["short_trade_cost"]]
        assert abs((nav-previous_nav)-pnl)<max(1,previous_nav)*1e-11
    daily=pd.DataFrame(values,index=dates,columns=columns)
    monthly=daily.nav.resample("ME").last().pct_change().iloc[1:]
    monthly.name="return"
    riskfree=rf.reindex(monthly.index.to_period("M")).to_numpy()
    excess=monthly.to_numpy()-riskfree
    years=len(monthly)/12
    sd=excess.std(ddof=1) if len(monthly)>1 else np.nan
    nav=daily.nav.to_numpy()
    previous_nav=daily.nav.shift(1).iloc[1:]
    long_net=(daily.long_price-daily.long_trade_cost).iloc[1:]/previous_nav
    short_net=(daily.short_price-daily.borrow_cost-daily.short_trade_cost).iloc[1:]/previous_nav
    cash_contribution=daily.cash_interest.iloc[1:]/previous_nav
    np.testing.assert_allclose(long_net+short_net+cash_contribution,daily.nav.pct_change().iloc[1:],atol=1e-11)
    metrics=dict(start=str(monthly.index[0].date()),end=str(monthly.index[-1].date()),months=len(monthly),
                 cagr=float(nav[-1]**(1/years)-1),annual_vol=float(monthly.std(ddof=1)*np.sqrt(12)),
                 sharpe=float(np.sqrt(12)*excess.mean()/sd) if sd>1e-12 else None,
                 max_drawdown=float(np.min(nav/np.maximum.accumulate(nav)-1)),
                 annual_turnover=float(daily.turnover.sum()/years),
                 fraction_short_sessions=float((daily.exposure_before.iloc[1:]<0).mean()),
                 average_long_exposure=float(daily.exposure_before.iloc[1:].clip(lower=0).mean()),
                 average_abs_short_exposure=float(-daily.exposure_before.iloc[1:].clip(upper=0).mean()),
                 max_drifted_long_exposure=float(max(daily.exposure_before.max(),daily.exposure_pretrade.max(),daily.exposure_after.max())),
                 max_drifted_short_exposure=float(-min(daily.exposure_before.min(),daily.exposure_pretrade.min(),daily.exposure_after.min())),
                 annual_arithmetic_long_contribution=float(long_net.sum()/years),
                 annual_arithmetic_short_contribution=float(short_net.sum()/years),
                 annual_arithmetic_cash_contribution=float(cash_contribution.sum()/years),
                 cumulative_long_net_pnl=float((daily.long_price-daily.long_trade_cost).sum()),
                 cumulative_short_net_pnl=float((daily.short_price-daily.borrow_cost-daily.short_trade_cost).sum()),
                 cumulative_cash_interest=float(daily.cash_interest.sum()),
                 cumulative_borrow_cost=float(daily.borrow_cost.sum()),
                 margin_covers=margin_calls,final_wealth=float(nav[-1]))
    np.testing.assert_allclose(1+metrics["cumulative_long_net_pnl"]+metrics["cumulative_short_net_pnl"]+metrics["cumulative_cash_interest"],nav[-1],rtol=1e-10)
    return ShortRun(daily,monthly,pd.DataFrame(records),metrics)


def experiment():
    OUT.mkdir(exist_ok=True)
    inputs,audit=load_inputs()
    base=make_signals(inputs["gold"],inputs["rf"],inputs["dgs2"],inputs["dff"])
    etf=make_signals(inputs["gld"],inputs["rf"],inputs["dgs2"],inputs["dff"])
    end=inputs["cutoff"]
    cases={
        "spot_long":("gold",base,"1976-07-01",end),
        "spot_2005":("gold",base,"2005-01-01",end),
        "gld_2005":("gld",base,"2005-01-01",end),
        "gld_own_2005_12":("gld",etf,"2005-12-01",end),
        "spot_pre_2005":("gold",base,"1976-07-01","2004-12-31"),
        "spot_2005_2014":("gold",base,"2005-01-01","2014-12-31"),
        "spot_2015":("gold",base,"2015-01-01",end),
        "spot_2020":("gold",base,"2020-01-01",end),
    }
    results={}
    summary=[]
    for case,(price_key,s,start,stop) in cases.items():
        for strategy in STRATEGIES:
            run=simulate_short(inputs[price_key],inputs["rf"],short_targets(s,strategy),s.signal_date,start,stop,buy_hold=strategy=="buy_hold")
            results[(case,strategy)]=run
            summary.append(dict(sample=case,strategy=strategy,scenario=CostScenario().name,**run.metrics))
        print(f"Completed {case}",flush=True)
    summary=pd.DataFrame(summary)
    summary.to_csv(OUT/"summary.csv",index=False)
    for case in cases:
        runs={strategy:results[(case,strategy)] for strategy in STRATEGIES}
        pd.DataFrame({name:run.monthly for name,run in runs.items()}).to_csv(OUT/f"returns_{case}.csv",index_label="month_end")
        pd.DataFrame({name:run.daily.nav for name,run in runs.items()}).to_csv(OUT/f"equity_{case}.csv",index_label="date")
        if case in ("spot_long","gld_2005"):
            for strategy in ("symmetric","strict_short_half","strict_short_half_fed"):
                runs[strategy].daily.to_csv(OUT/f"ledger_{case}_{strategy}.csv",index_label="date")
                runs[strategy].trades.to_csv(OUT/f"trades_{case}_{strategy}.csv",index=False)
    targets=base.copy()
    for name in STRATEGIES:
        targets[f"target_{name}"]=short_targets(base,name)
    targets.to_csv(OUT/"signals_and_targets.csv",index_label="month_end")
    scenarios=[CostScenario(),CostScenario(name="borrow_0pct",borrow_annual=0),CostScenario(name="borrow_3pct",borrow_annual=.03),
               CostScenario(name="ideal_full_rf_no_borrow",borrow_annual=0,restricted_multiple=0),
               CostScenario(name="rebate_rf_minus_50bps",restricted_mode="rf_minus_50bps"),
               CostScenario(name="free_cash_rf_minus_50bps",free_cash_spread=.005),
               CostScenario(name="transaction_20bps",transaction_bps=20)]
    sensitivity=[]
    sensitivity_names=("long_only","symmetric","strict_short_half","strict_short_half_fed")
    for scenario in scenarios:
        for case in ("spot_long","spot_2005","gld_2005"):
            price_key,s,start,stop=cases[case]
            for strategy in sensitivity_names:
                run=results[(case,strategy)] if scenario==CostScenario() else simulate_short(inputs[price_key],inputs["rf"],short_targets(s,strategy),s.signal_date,start,stop,scenario)
                sensitivity.append(dict(sample=case,strategy=strategy,variant=scenario.name,**run.metrics))
        print(f"Completed sensitivity {scenario.name}",flush=True)
    for window in (21,126,252,"ewma60"):
        s=make_signals(inputs["gold"],inputs["rf"],inputs["dgs2"],inputs["dff"],vol_window=window)
        for case in ("spot_long","spot_2005","gld_2005"):
            price_key,_,start,stop=cases[case]
            for strategy in ("long_only","strict_short_half","strict_short_half_fed"):
                run=simulate_short(inputs[price_key],inputs["rf"],short_targets(s,strategy),s.signal_date,start,stop)
                sensitivity.append(dict(sample=case,strategy=strategy,variant=f"vol_{window}",**run.metrics))
    sensitivity=pd.DataFrame(sensitivity)
    sensitivity.to_csv(OUT/"sensitivity.csv",index=False)
    comparisons=[]
    pairs=[("symmetric","long_only"),("symmetric","symmetric_long_control"),("strict_short_half","long_only"),
           ("strict_short_half_fed","long_only"),("strict_short_half_fed","strict_short_half")]
    for case in ("spot_long","spot_2005","gld_2005"):
        for a,b in pairs:
            comparisons.append(dict(sample=case,strategy_a=a,strategy_b=b,**bootstrap_sharpe_difference(results[(case,a)].monthly,results[(case,b)].monthly,inputs["rf"])))
    comparisons=pd.DataFrame(comparisons)
    comparisons.to_csv(OUT/"bootstrap.csv",index=False)
    # Preserve exact input/version provenance, separate from original research output.
    audit["short_costs_source"]="https://www.interactivebrokers.com/en/pricing/short-sale-cost.php"
    audit["short_cost_warning"]="Borrowing fee and collateral/rebate cases are assumptions, not retrieved historical lending quotes or stock availability."
    (OUT/"data_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf8")
    files=["short_protocol.json","short_backtest.py","backtest.py","raw/goldprice_history.csv","raw/gld_yahoo_explicit_daily.json","raw/fama_french_monthly.zip","raw/fed_treasury_daily.csv","raw/dbnomics_dff.json"]
    metadata={"as_of":"2026-11-20","cutoff":str(end.date()),"numpy":np.__version__,"pandas":pd.__version__,
              "sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
              "primary_scenario":CostScenario().__dict__}
    (OUT/"run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    make_report(summary,sensitivity,comparisons)
    main=summary[summary["sample"].isin(["spot_long","spot_2005","gld_2005"]) & summary.strategy.isin(sensitivity_names)]
    print(main[["sample","strategy","cagr","sharpe","max_drawdown","annual_arithmetic_short_contribution"]].to_string(index=False),flush=True)


def make_report(summary,sensitivity,comparisons):
    sys.path.insert(0,str(ROOT/".deps"))
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"mpl_config"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.2})
    strategies=["long_only","symmetric","strict_short_half","strict_short_half_fed"]
    labels=["Long only","Symmetric L/S","Strict short, half risk","Strict short + Fed"]
    colors=["#416f9d","#b15a58","#23897b","#785f9c"]
    cases=["spot_long","spot_2005","gld_2005"]
    fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained")
    for j,(strategy,label,color) in enumerate(zip(strategies,labels,colors)):
        y=[summary.loc[(summary["sample"]==case)&(summary.strategy==strategy),"sharpe"].iloc[0] for case in cases]
        bars=ax.bar(np.arange(3)+(j-1.5)*.19,y,.19,label=label,color=color)
        ax.bar_label(bars,fmt="%.2f",fontsize=8,padding=3)
    ax.set_xticks(np.arange(3),["Spot: 1976-07 onward","Spot: 2005-01 onward","GLD execution: 2005-01 onward"])
    ax.set_ylabel("Annualized excess Sharpe")
    ax.set_title("Does adding gold shorts improve Sharpe? | through September 2026",loc="left",fontweight="bold")
    ax.legend(frameon=False,ncol=2,fontsize=9)
    fig.savefig(OUT/"sharpe_comparison.png",dpi=170)
    plt.close(fig)
    equity=pd.read_csv(OUT/"equity_gld_2005.csv",index_col=0,parse_dates=True)
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,layout="constrained",gridspec_kw={"height_ratios":[2,1]})
    for strategy,label,color in zip(strategies,labels,colors):
        nav=equity[strategy]
        axes[0].plot(nav.index,nav,label=label,color=color,lw=1.3)
        axes[1].plot(nav.index,(nav/nav.cummax()-1)*100,color=color,lw=1)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Growth of USD 1 (log scale)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[0].set_title("GLD execution | borrow fee scenario 1% p.a.; no short-proceeds interest",loc="left",fontweight="bold",fontsize=12)
    axes[0].legend(frameon=False,ncol=2,fontsize=9)
    fig.savefig(OUT/"gld_equity_drawdown.png",dpi=170)
    plt.close(fig)
    display=summary[summary["sample"].isin(cases)&summary.strategy.isin(strategies)].copy()
    display=display[["sample","strategy","cagr","sharpe","max_drawdown","annual_arithmetic_short_contribution","fraction_short_sessions"]]
    display["strategy"]=display.strategy.map(NAMES)
    for column in ("cagr","max_drawdown","annual_arithmetic_short_contribution","fraction_short_sessions"):
        display[column]=display[column].map(lambda x:f"{x:.2%}")
    display["sharpe"]=display.sharpe.map(lambda x:f"{x:.3f}")
    display.columns=["样本","策略","年化收益","超额夏普","最大回撤","空头算术年化贡献","做空交易日占比"]
    def table(d):
        return '<div class="scroll">'+d.to_html(index=False,border=0,float_format=lambda x:f"{x:.4f}")+'</div>'
    analysis=[]
    for case in cases:
        d=summary[summary["sample"]==case].set_index("strategy")
        analysis.append(f'<li>{case}：只做多夏普 {d.loc["long_only","sharpe"]:.3f}；对称多空 {d.loc["symmetric","sharpe"]:.3f}；严格半风险空头 {d.loc["strict_short_half","sharpe"]:.3f}；加入利率确认 {d.loc["strict_short_half_fed","sharpe"]:.3f}。</li>')
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GOLD-001 做空策略夏普测试</title>
<style>body{{font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;color:#22303d;max-width:1200px;margin:36px auto;padding:0 24px}}h1,h2{{line-height:1.3}}a{{color:#245e9b}}img{{width:100%;height:auto}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:13px;width:100%;white-space:nowrap}}td,th{{padding:8px 10px;text-align:right;border-bottom:1px solid #dce2e8}}th{{background:#edf2f6}}td:first-child,th:first-child{{text-align:left}}.note{{border-left:4px solid #a84e69;padding:10px 18px;background:#f8f1f3}}code{{background:#eef2f6;padding:2px 5px}}</style>
<h1>黄金策略：加入空头之后的夏普比率</h1><p>研究日期：2026-11-20 · 数据截止：2026-09-30 · GOLD-001-SHORT v0.1.0</p>
<p class="note">本轮在看到新策略表现前固定规则，保留全部失败结果。借券费1%年化、受限资金不计息等为公开声明的成本情景，不是实际历史GLD借券报价。没有取得借券可用性和召回记录，因此属于成本情景下的历史模拟，不等同于可直接执行的券商账户回测。</p>
<h2>主要结果</h2><ul>{''.join(analysis)}</ul>{table(display)}<img src="sharpe_comparison.png" alt="三种样本的夏普比较"><img src="gld_equity_drawdown.png" alt="GLD执行下的净值与回撤">
<h2>规则对照</h2><ul><li>原多头：保持上一轮6＋12月超额动量及63日波动率仓位。最大多头目标100%。</li><li>对称多空：六、十二个月超额动量各取正负号，平均后乘15%/波动率。两个为正做多、两个为负做空、方向冲突持有现金。目标范围−100%至100%。匹配多头对照保留它完全相同的多头条件，用于区分改变多头规则和增加空头的影响。</li><li>严格半风险空头：保留原多头规则；仅当多头目标为0，且六、十二个月价格累计收益均为负，才做空。空头目标为−min(50%,0.5×15%/波动率)。否则现金。</li><li>利率确认：严格半风险空头再要求两年期收益率不低于联邦基金有效利率。多头条件保持原样。</li><li>所有规则月末计算、下一交易日收盘执行，起止清仓及每次调仓均计入单边5基点成本。仓位上限约束调仓目标；月中权重可以漂移。</li></ul>
<h2>卖空账户的处理</h2><p>卖空所得资金不能自动全部视作可自由投资的现金。主情景在每日开始将空头市值的102%作为受限现金，不计息；其余可用现金取得与上一轮相同的国库券收益。借券费按前一交易日空头市值及日历天数计提，ACT/365.25。若日终净值低于空头市值的50%，模拟按该收盘价付费平仓，等待下一次月度信号。该阈值为研究假设；实际券商规则和盘中事件尚未模拟。<a href="https://www.interactivebrokers.com/en/pricing/short-sale-cost.php">券商关于借券费与卖空资金利息的说明</a>。</p>
<h2>空头贡献与所有对照</h2><p>空头贡献为每日空头价格损益减借券费及空头交易成本后，除以前一日净值，再求和并除以年数的算术年化贡献；不是独立空头CAGR。多头、空头与现金贡献逐日精确加总为组合收益。真实GLD价格执行的样本从2005年1月开始，采用长历史现货信号；全GLD信号版本需等12个月真实历史形成，从2005年12月开始，起点不同不能直接归因于报价来源。</p>{table(summary)}
<h2>差异的不确定性</h2><p>成对循环分块bootstrap，12个月区块，2000次，固定种子20261120。差值为A夏普减B夏普。置信区间跨过0时，不把点估计提高视为稳定改进；重采样正值比例不是未来赚钱概率。</p>{table(comparisons)}
<h2>全部成本与窗口敏感性</h2><p>borrow_0pct和borrow_3pct改变借券费；ideal_full_rf_no_borrow是全部现金取得RF且不收借券费的理想化诊断。rebate_rf_minus_50bps给受限资金部分利息。free_cash_rf_minus_50bps降低可用现金利息。窗口变体为21、126、252日和EWMA(com=60)，均事先声明，未根据表现挑选。</p>{table(sensitivity)}
<h2>数据与可复现文件</h2><p>沿用<a href="../results/report.html">上一轮数据审计与报告</a>，无补造期货换月或历史借券数据。</p><ul><li><a href="summary.csv">主结果CSV</a> · <a href="sensitivity.csv">全部敏感性</a> · <a href="bootstrap.csv">夏普差异置信区间</a></li><li><a href="signals_and_targets.csv">逐月信号与目标</a> · <a href="ledger_gld_2005_strict_short_half.csv">GLD严格空头每日损益账本</a> · <a href="trades_gld_2005_strict_short_half.csv">逐笔调仓</a></li><li><a href="../short_protocol.json">固定研究规则</a> · <a href="../short_backtest.py">回测代码</a> · <a href="run_metadata.json">版本与原始文件哈希</a> · <a href="data_audit.json">数据说明</a></li></ul></html>'''
    (OUT/"report.html").write_text(body,encoding="utf8")


if __name__=="__main__":
    if "--render-only" in sys.argv:
        make_report(pd.read_csv(OUT/"summary.csv"),pd.read_csv(OUT/"sensitivity.csv"),pd.read_csv(OUT/"bootstrap.csv"))
    else:
        experiment()
