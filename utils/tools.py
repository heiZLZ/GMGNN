from datetime import datetime
import torch
import numpy as np
import pandas as pd

# 30/12/2023 -> 2023-12-30
# str -> str
def transdatestr_1(date_str):

    date_obj = datetime.strptime(date_str, "%d/%m/%Y")
    formatted_date = date_obj.strftime("%Y-%m-%d")

    return formatted_date

# 2023-12-30 -> 30/12/2023
# str -> str
def transdatestr_2(date_str):

    date_obj = datetime.strptime(date_str, "%Y-%m-%d")
    formatted_date = date_obj.strftime("%d/%m/%Y")

    return formatted_date

def build_graph_data(node_features, adj_matrix):
    """
    构建图数据。
    参数：
    - node_features: 节点特征张量，形状为 (stock_size, input_dim)。
    - adj_matrix: 相关性矩阵，形状为 (stock_size, stock_size)。
    返回：
    - edge_index, edge_weight, edge_attr: 边索引，边权重，边特征。
    """
    edge_index = torch.nonzero(adj_matrix, as_tuple=False).T  # (2, num_edges)
    edge_weight = adj_matrix[edge_index[0], edge_index[1]]  # (num_edges,)
    edge_attr = (node_features[edge_index[0]] + node_features[edge_index[1]]) / 2.0 # (num_edges, input_dim)

    return edge_index, edge_weight, edge_attr

def top_k_trade_mean(df, top_k=30):
    """
    执行Top30策略，计算每个日期的策略收益率。
    参数：
    - df (DataFrame): 包含kdcode, dt, label, prediction的DataFrame。
    - top_k (int): 每天选取的前k个股票（默认为30）。
    返回：
    - daily_returns_df (pd.DataFrame): 每天的策略收益率。
    """
    df.sort_values(by=['dt', 'prediction'], ascending=[True, False], inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    daily_returns = []
    for date, group in df.groupby('dt'):
        top_k_stocks = group.head(top_k)
        daily_return = top_k_stocks['label'].mean() # 直接取收益率的均值
        daily_returns.append(daily_return)

    daily_returns_df = pd.DataFrame({
        'dt': df['dt'].unique(),
        'daily_return': daily_returns
    })
    return daily_returns_df

def top_k_trade_close(df, top_k=30):
    """
    执行Top30模拟策略，计算每个日期的资产以计算收益率。
    参数：
    - df (DataFrame): 包含kdcode, dt, label, close的DataFrame。其中 close 为未归一化的值。
    - top_k (int): 每天选取的前k个股票（默认为30）。
    返回：
    - daily_returns_df (pd.DataFrame): 每天的策略收益率。
    """
    init_cash = top_k * 1000 # 初始资产
    stock_num = df['kdcode'].nunique()
    buy_kdcode = pd.DataFrame({
        'kdcode': df['kdcode'].unique(),
        'gushu': np.zeros(stock_num),
        'value': np.zeros(stock_num),
    }) # 每只股票购买的股数
    df.sort_values(by=['dt', 'prediction'], ascending=[True, False], inplace=True) # dt降序 prediction增序
    df.reset_index(drop=True, inplace=True)

    last_top_k_stocks = None
    daily_cash = []
    for date, group in df.groupby('dt'):
        top_k_stocks = group.head(top_k)

        if last_top_k_stocks is None: # 先卖
            last_top_k_stocks = top_k_stocks.kdcode.values
        else:
            buy_kdcode['value'] = 0
            for kdcode in last_top_k_stocks:
                close = group.loc[group['kdcode'] == kdcode, 'close'].item()
                gushu = buy_kdcode.loc[buy_kdcode['kdcode'] == kdcode, 'gushu'].item()
                buy_kdcode.loc[buy_kdcode['kdcode'] == kdcode, 'value'] = gushu * close # 收盘价卖出
            init_cash =  init_cash + buy_kdcode['value'].sum()
            last_top_k_stocks = top_k_stocks.kdcode.values # 更新
        buy_kdcode['gushu'] = 0 # 重置
        buy_kdcode['value'] = 0

        money = init_cash / top_k
        for i in top_k_stocks.index.values: # 再买
            gushu = int(money / top_k_stocks.loc[i, 'close'])
            mask = buy_kdcode['kdcode'] == top_k_stocks.loc[i, 'kdcode']
            buy_kdcode.loc[mask, 'gushu'] = gushu
            buy_kdcode.loc[mask, 'value'] = gushu * top_k_stocks.loc[i, 'close'] # 收盘价买入
        init_cash = init_cash - buy_kdcode['value'].sum()
        daily_cash.append(init_cash + buy_kdcode['value'].sum()) # 今天买入卖出后的资产
    daily_returns_df = pd.DataFrame({
        'dt': df['dt'].unique(),
        'daily_cash': daily_cash
    })

    daily_returns_df['daily_return'] = daily_returns_df['daily_cash'].pct_change()
    daily_returns_df['daily_return'] = daily_returns_df['daily_return'].fillna(0)

    return daily_returns_df

def daily_mean(df):
    """
    计算大盘日平均收益率
    参数：
    - df (DataFrame): 包含kdcode, dt, label的DataFrame。
    返回：
    - daily_mean_df (pd.DataFrame): 每天的平均收益率。
    """
    daily_mean_df = pd.DataFrame({
            'dt': df['dt'].unique(),
            'daily_return': df.groupby('dt')['label'].mean().values
        })
    return daily_mean_df

def calculate_performance_metrics_bydate(df):
    """
    计算策略的绩效指标：年化收益率、年化波动率、最大回撤、夏普比率、Calmar比率、信息比率。
    参数：
    - df (pd.DataFrame): 每日策略收益率。
    返回：
    - metrics_df (pd.DataFrame): 包含绩效指标的df。
    """
    # 年化收益率
    daily_cumulative_return = (1 + df['daily_return']).prod()
    annualized_return = daily_cumulative_return ** (252 / len(df)) - 1

    # 年化波动率 = 日波动率 * √252 
    annualized_volatility = df['daily_return'].std() * np.sqrt(252)

    # 计算最大回撤 
    df['cumulative_return'] = (1 + df['daily_return']).cumprod() 
    running_max = df['cumulative_return'].cummax()
    drawdown = (df['cumulative_return'] - running_max) / running_max
    max_drawdown = drawdown.min()

    # 夏普比率
    risk_free_rate = 0.00
    sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility

    # Calmar比率 = 年化收益率 / 最大回撤 
    calmar_ratio = annualized_return / abs(max_drawdown)

    # 信息比率（IR）
    benchmark_return = risk_free_rate / 252 
    excess_return = df['daily_return'] - benchmark_return
    information_ratio = excess_return.mean() / excess_return.std()

    # 返回绩效指标
    metrics = {
        '年化收益率ARR': annualized_return,
        '年华波动率AVol': annualized_volatility,
        '最大回撤MDD': max_drawdown,
        '夏普比率ASR': sharpe_ratio,
        'Calmar比率CR': calmar_ratio,
        '信息比率IR': information_ratio
    }
    
    metrics_df = pd.DataFrame([metrics])

    return metrics_df

def cuda_cache_empty(num=0):
    """
    清除cuda num的缓存
    参数：
    - num(int): 第几个cuda,默认为0
    """
    import torch
    with torch.cuda.device(num):
        torch.cuda.empty_cache()