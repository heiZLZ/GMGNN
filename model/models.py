import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from model.layers import *
import torch.nn.functional as F
from scipy.sparse import csr_matrix

class StockDataset(Dataset):
    """
    自定义股票数据集。
    对股票价格数据和新闻文本数据进行编码和读取。
    """
    def __init__(self, price_data, text_idx_data, market_data, history_window, device, mode=0):
        """
        初始化股票数据集。
        参数：
        - price_data (pd.DataFrame): 股票价格数据，包含每只股票的每日价格信息。
        - text_idx_data (pd.DataFrame): 新闻文本标识数据，包含股票代码、日期及新闻索引。
        - market_data (pd.DataFrame): 股票市场数据，包含每只股票的每日市场信息。
        - history_window (int): 历史时间窗口长度，用于构建历史数据。
        - device (torch.device): 设备信息 (CPU 或 GPU)。
        - model (int): 是否返回 kdcode dt 序列
        """
        self.price_data = price_data
        self.text_idx_data = text_idx_data
        self.market_data = market_data
        self.history_window = history_window
        self.device = device
        self.mode = mode

        self.price_data.sort_values(by=['kdcode', 'dt'], inplace=True)
        self.price_data.reset_index(drop=True, inplace=True)
        self.text_idx_data.sort_values(by=['kdcode', 'dt'], inplace=True)
        self.text_idx_data.reset_index(drop=True, inplace=True)
        self.market_data.sort_values(by=['kdcode', 'dt'], inplace=True)
        self.market_data.reset_index(drop=True, inplace=True)
        
        self.stock_codes = price_data['kdcode'].unique()
        self.dates = price_data['dt'].unique()

    def __len__(self):
        """
        返回数据集的长度，即总的时间序列长度减去历史窗口长度。
        """
        return len(self.dates) - self.history_window

    def __getitem__(self, idx):
        """
        根据索引获取一个样本的数据，包括价格数据和文本数据。
        参数：
        - idx (int): 索引值。
        返回：
        - price_sequences (torch.Tensor): 价格特征序列。
        - label_sequences (torch.Tensor): label序列。
        - close_sequences (torch.Tensor): close序列。
        - market_sequences (torch.Tensor): 市场特征序列。
        - kdcode_sequences (np.array): 与label对应的股票代码，形状为 (stock_size, )。mode为0时返回空数组。
        - dt_sequences (np.array): 与label对应的时间信息，形状为 (stock_size, )。mode为0时返回空数组。
        """
        date = self.dates[idx + self.history_window] # 假设idx=1，则1+7=8
        start_date = self.dates[idx] # 1
        price_window = self.price_data[(self.price_data['dt'] >= start_date) & (self.price_data['dt'] <= date)] # [1, 8]
        text_window = self.text_idx_data[(self.text_idx_data['dt'] >= start_date) & (self.text_idx_data['dt'] < date)] # [1, 8)
        market_window = self.market_data[(self.market_data['dt'] >= start_date) & (self.market_data['dt'] < date)] # [1, 8)

        text_matrix = self.generate_text_matrix(text_window)
        price_sequences, label_sequences, close_sequences, kdcode_sequences, dt_sequences = self.get_price_sequences(price_window)
        market_sequences = self.get_market_sequences(market_window)

        return text_matrix, price_sequences, label_sequences, close_sequences, market_sequences, kdcode_sequences, dt_sequences

    def generate_text_matrix(self, text_window):
        """
        生成文本关系矩阵。
        参数：
        - text_window (pd.DataFrame): 当前时间窗口内的新闻文本索引数据。
        返回：
        - text_matrix (torch.Tensor): 时间窗口内的文本关系矩阵，形状为 (stock_size, stock_size)。
        """
        assert text_window['kdcode'].nunique() == len(self.stock_codes), "text_window不包括所有股票"
        stock_list = self.stock_codes
        text_window = text_window.dropna(subset=['idx'])
        idx_list = text_window['idx'].unique()

        stock_to_id = {stock: i for i, stock in enumerate(stock_list)}
        idx_to_id = {idx: i for i, idx in enumerate(idx_list)}

        # 构建稀疏矩阵 M，形状 [stocks_size, idx_size]
        row = text_window['kdcode'].map(stock_to_id).values
        col = text_window['idx'].map(idx_to_id).values
        data = np.ones(len(text_window), dtype=int)  # 出现一次就记 1
        M = csr_matrix((data, (row, col)), shape=(len(stock_list), len(idx_list)))

        # 计算股票间的相同 idx 计数：M @ M.T
        adj_matrix = (M @ M.T).toarray()  # (stocks_size, stocks_size)
        assert (adj_matrix.shape[0] == len(self.stock_codes)) and (adj_matrix.shape[1] == len(self.stock_codes)), "text_matrix形状不符预期"
        total_idx_count = np.array(M.sum(axis=1)).flatten()
        adj_matrix = adj_matrix / (total_idx_count[:, None] + 1e-8)
        np.fill_diagonal(adj_matrix, 1.0)

        return torch.tensor(adj_matrix, dtype=torch.float32).to(self.device)

    def get_price_sequences(self, price_window):
        """
        获取价格序列数据。
        参数：
        - price_window (pd.DataFrame): 当前时间窗口内的价格数据。
        返回：
        - price_sequences (torch.Tensor): 时间窗口内的价格序列，形状为 (stock_size, history_window, feature_dim)。
        - label_sequences (torch.Tensor): 时间窗口内的 label 序列，形状为 (stock_size,)。
        - close_sequences (torch.Tensor): 时间窗口内的 close 序列，形状为 (stock_size, history_window)。
        - kdcode_sequences (np.array): 与label对应的股票代码，形状为 (stock_size, )。mode为0时返回空数组。
        - dt_sequences (np.array): 与label对应的时间信息，形状为 (stock_size, )。mode为0时返回空数组。
        """
        price_sequences = []
        label_sequences = []
        close_sequences = []
        kdcode_sequences = []
        dt_sequences = []
        assert price_window['kdcode'].nunique() == len(self.stock_codes), "price window不包括所有股票"
        for kdcode in self.stock_codes:
            stock_prices = price_window[price_window['kdcode'] == kdcode].sort_values('dt')
            
            price_seq = stock_prices[['close', 'open', 'high', 'low', 'volume']].values[:-1, :] # shape: [history_window, feature_dim]
            price_sequences.append(price_seq)

            label_seq = stock_prices['label'].values[-1] # shape: [1, ]
            label_sequences.append(label_seq)
            
            close_seq = stock_prices[['close']].values[:-1, 0] # shape: [history_window, ]
            close_sequences.append(close_seq)

            if self.mode:
                kdcode_seq = stock_prices['kdcode'].values[-1] # shape: [1, ]
                kdcode_sequences.append(kdcode_seq)

                dt_seq = stock_prices['dt'].values[-1] # shape: [1, ]
                dt_sequences.append(dt_seq)

        return (
            torch.tensor(np.array(price_sequences), dtype=torch.float32).to(self.device),
            torch.tensor(np.array(label_sequences), dtype=torch.float32).to(self.device),
            torch.tensor(np.array(close_sequences), dtype=torch.float32).to(self.device),
            np.array(kdcode_sequences),
            np.array(dt_sequences)
        )
    
    def get_market_sequences(self, market_window):
        """
        获取市场序列数据。
        参数：
        - market_window (pd.DataFrame): 当前时间窗口内的市场数据。
        返回：
        - market_sequences (torch.Tensor): 时间窗口内的市场序列，形状为 (stock_size, history_window, feature_dim)。
        """
        market_sequences = []
        assert market_window['kdcode'].nunique() == len(self.stock_codes), "market window不包括所有股票"
        for kdcode in self.stock_codes:
            stock_market = market_window[market_window['kdcode'] == kdcode].sort_values('dt')
            
            market_seq = stock_market[['em_quote_amplitude','em_quote_pb','em_quote_pe','fin_valuation_dividend_yield','s_dq_mv', 's_dq_turn']].values # shape: [history_window, feature_dim]
            market_sequences.append(market_seq)

        return torch.tensor(np.array(market_sequences), dtype=torch.float32).to(self.device)

class UnifiedEncoder(nn.Module):
    """
    整合的编码器模块
    包含股票价格编码器、市场信息编码器。
    """
    def __init__(self, price_input_dim, market_input_dim, price_hidden_dim, market_hidden_dim):
        """
        初始化整合编码器。
        参数：
        - price_input_dim (int): 股票价格特征输入维度。
        - market_input_dim (int):市场信息特征输入维度。
        - price_hidden_dim (int): price GRU的隐藏层维度。
        - market_hidden_dim (int): market GRU的隐藏层维度。
        """
        super(UnifiedEncoder, self).__init__()
        self.price_encoder = StockPriceEncoder(price_input_dim, price_hidden_dim)
        self.market_encoder = StockMarketEncoder(market_input_dim, market_hidden_dim)

    def forward(self, price_sequences, market_sequences):
        """
        前向传播
        参数：
        - price_sequences (torch.Tensor): 股票价格序列，形状为 (stock_size, history_window, price_input_dim)。
        - market_sequences (torch.Tensor): 市场信息序列，形状为 (stock_size, history_window, market_input_dim)。
        返回：
        - price_encoded (torch.Tensor): 股票价格编码张量，形状为 (stock_size, price_hidden_dim)。
        - market_encoded (torch.Tensor): 市场信息编码张量，形状为 (stock_size, market_hidden_dim)。
        """
        price_encoded = self.price_encoder(price_sequences)
        market_encoded = self.market_encoder(market_sequences)
        return price_encoded, market_encoded

class MultiGraphGAT(nn.Module):
    def __init__(self, input_dim, input_market_dim, hidden_dim, hidden_market_dim, output_dim=1, heads=1, dropout=0.2, graph_num=3):
        super(MultiGraphGAT, self).__init__()
        self.input_dim = input_dim
        self.input_market_dim = input_market_dim
        self.hidden_dim = hidden_dim
        self.hidden_market_dim = hidden_market_dim
        self.output_dim = output_dim
        self.heads = heads
        self.dropout = dropout
        self.graph_num = graph_num

        self.relation_0 = RelationWeight(input_market_dim, hidden_market_dim) # 引入市场信息对关系边权重进行更新
        self.gat_0 = GATConvWithEdgeInteraction(input_dim, hidden_dim, heads, dropout) # 嵌入边交互模型的GATConv层进行图的学习和训练
        self.tanh_0 = nn.Tanh()

        self.relation_1 = RelationWeight(input_market_dim, hidden_market_dim)
        self.gat_1 = GATConvWithEdgeInteraction(input_dim, hidden_dim, heads, dropout)
        self.tanh_1 = nn.Tanh()

        self.relation_2 = RelationWeight(input_market_dim, hidden_market_dim)
        self.gat_2 = GATConvWithEdgeInteraction(input_dim, hidden_dim, heads, dropout)
        self.tanh_2 = nn.Tanh()

        self.attn_layer = nn.Linear(hidden_dim * heads * graph_num, graph_num, bias=False)  # 权重向量的学习
        self.fc_out = nn.Sequential( # 最终的全连接层，用于回归
            nn.Linear(hidden_dim * heads, output_dim),
            nn.Tanh()
        )

    def forward(self, x, market_x, 
                edge_index_0, edge_weight_0, edge_attr_0, 
                edge_index_1, edge_weight_1, edge_attr_1,
                edge_index_2, edge_weight_2, edge_attr_2):
        """
        - x: [num_nodes, input_dim] 节点特征
        - market_x : [num_nodes, input_market_dim] 市场特征
        - edge_index_0, edge_weight_0, edge_attr_0: 图 0 的信息
        - edge_index_1, edge_weight_1, edge_attr_1: 图 1 的信息
        - edge_index_2, edge_weight_2, edge_attr_2: 图 2 的信息
        """
        # 对3种图进行GATConv
        edge_weight_0_new = self.relation_0(market_x[edge_index_0[0]], market_x[edge_index_0[1]]).squeeze()
        edge_weight_0_update = edge_weight_0 * edge_weight_0_new
        out_0 = self.gat_0(x, edge_index_0, edge_weight_0_update, edge_attr_0, edge_attr_1, edge_attr_2)
        out_0 = self.tanh_0(out_0)
        # print('#0', out_0)

        edge_weight_1_new = self.relation_1(market_x[edge_index_1[0]], market_x[edge_index_1[1]]).squeeze()
        edge_weight_1_update = edge_weight_1 * edge_weight_1_new
        out_1 = self.gat_1(x, edge_index_1, edge_weight_1_update, edge_attr_1, edge_attr_0, edge_attr_2)
        out_1 = self.tanh_1(out_1)
        # print('#1', out_1)

        edge_weight_2_new = self.relation_2(market_x[edge_index_2[0]], market_x[edge_index_2[1]]).squeeze()
        edge_weight_2_update = edge_weight_2 * edge_weight_2_new
        out_2 = self.gat_2(x, edge_index_2, edge_weight_2_update, edge_attr_2, edge_attr_0, edge_attr_1)
        out_2 = self.tanh_2(out_2)
        # print('#2', out_2)

        # 聚合三种图的输出，进入注意力机制加权
        out_combined = torch.cat([out_0, out_1, out_2], dim=1) # 每个节点的图特征 [num_nodes, hidden_dim * heads * graph_num]
        attention_weights = self.attn_layer(out_combined)  # [num_nodes, graph_num] 每个节点在每种图里的得分
        attention_weights = F.softmax(attention_weights, dim=-1).unsqueeze(2).repeat(1, 1, self.hidden_dim * self.heads)  # 归一化得分并复制拓展为[num_nodes, graph_num, hidden_dim * heads]

        # 加权聚合三种图的输出
        out_combined = out_combined.view(out_combined.shape[0], self.graph_num, -1) # [num_nodes, graph_num, hidden_dim * heads]
        weighted_sum = (out_combined * attention_weights).sum(axis=1)  # [num_nodes, hidden_dim * heads]

        # 最终输出
        out_final = self.fc_out(weighted_sum)  # [num_nodes, output_dim] # [num_nodes, 1]
        return out_final