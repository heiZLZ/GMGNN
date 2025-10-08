import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import softmax

class PriceAcrossAttention(nn.Module):
    """
    时间注意力机制模块
    用于对时间序列中每个时间步的编码张量进行加权，学习不同时间点的重要性。
    """
    def __init__(self, hidden_dim):
        """
        初始化注意力模块。
        参数：
        - hidden_dim (int): 隐藏层维度（GRU输出的张量维度）。
        """
        super(PriceAcrossAttention, self).__init__()
        self.weight = nn.Parameter(torch.randn(hidden_dim, hidden_dim))  # 注意力权重矩阵
        self.softmax = nn.Softmax(dim=1)  # 归一化操作

    def forward(self, gru_output):
        """
        前向传播
        参数：
        - gru_output (torch.Tensor): GRU的输出张量，形状为 (stock_size, history_window, hidden_dim)。
        返回：
        - torch.Tensor: 加权后的上下文张量，形状为 (stock_size, hidden_dim)。
        """
        # 计算注意力分数
        query = torch.mean(gru_output, dim=1, keepdim=True)  # 平均池化获取全局上下文，形状 (stock_size, 1, hidden_dim)
        attention_scores = torch.matmul(query, self.weight @ gru_output.transpose(1, 2))  # (stock_size, 1, history_window)
        attention_weights = self.softmax(attention_scores)  # 归一化权重，形状 (stock_size, 1, history_window)
        # 通过加权求和计算上下文张量
        context_vector = torch.sum(attention_weights @ gru_output, dim=1)  # (stock_size, hidden_dim)
        return context_vector

class StockPriceEncoder(nn.Module):
    """
    股票价格编码器模块
    通过GRU和时间注意力机制处理股票价格数据。
    """
    def __init__(self, input_dim, hidden_dim):
        """
        初始化股票价格编码器。
        参数：
        - input_dim (int): 股票价格特征的输入维度。
        - hidden_dim (int): GRU的隐藏层维度。
        """
        super(StockPriceEncoder, self).__init__()
        self.price_gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.across_attention = PriceAcrossAttention(hidden_dim)

    def forward(self, price_sequences):
        """
        前向传播
        参数：
        - price_sequences (torch.Tensor): 股票价格序列，形状为 (stock_size, history_window, input_dim)。
        返回：
        - encoded_vectors (torch.Tensor): 编码后的价格特征张量，形状为 (stock_size, hidden_dim)。
        """
        gru_output, _ = self.price_gru(price_sequences)  # (stock_size, history_window, hidden_dim) # 所有时间步的隐藏变量
        encoded_vectors = self.across_attention(gru_output)
        return encoded_vectors

class MarketAcrossAttention(nn.Module):
    """
    时间注意力机制模块
    用于对时间序列中每个时间步的编码张量进行加权，学习不同时间点的重要性。
    """
    def __init__(self, hidden_dim):
        """
        初始化注意力模块。
        参数：
        - hidden_dim (int): 隐藏层维度（GRU输出的张量维度）。
        """
        super(MarketAcrossAttention, self).__init__()
        self.weight = nn.Parameter(torch.randn(hidden_dim, hidden_dim))  # 注意力权重矩阵
        self.softmax = nn.Softmax(dim=1)  # 归一化操作

    def forward(self, gru_output):
        """
        前向传播
        参数：
        - gru_output (torch.Tensor): GRU的输出张量，形状为 (stock_size, history_window, hidden_dim)。
        返回：
        - torch.Tensor: 加权后的上下文张量，形状为 (stock_size, hidden_dim)。
        """
        # 计算注意力分数
        query = torch.mean(gru_output, dim=1, keepdim=True)  # 平均池化获取全局上下文，形状 (stock_size, 1, hidden_dim)
        attention_scores = torch.matmul(query, self.weight @ gru_output.transpose(1, 2))  # (stock_size, 1, history_window)
        attention_weights = self.softmax(attention_scores)  # 归一化权重，形状 (stock_size, 1, history_window)
        # 通过加权求和计算上下文张量
        context_vector = torch.sum(attention_weights @ gru_output, dim=1)  # (stock_size, hidden_dim)
        return context_vector

class StockMarketEncoder(nn.Module):
    """
    市场信息编码器模块
    通过GRU和时间注意力机制处理市场信息数据。
    """
    def __init__(self, input_dim, hidden_dim):
        """
        初始化市场信息编码器。
        参数：
        - input_dim (int): 市场信息特征的输入维度。
        - hidden_dim (int): GRU的隐藏层维度。
        """
        super(StockMarketEncoder, self).__init__()
        self.market_gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.across_attention = MarketAcrossAttention(hidden_dim)

    def forward(self, market_sequences):
        """
        前向传播
        参数：
        - market_sequences (torch.Tensor): 市场信息序列，形状为 (stock_size, history_window, input_dim)。
        返回：
        - encoded_vectors (torch.Tensor): 编码后的市场特征张量，形状为 (stock_size, hidden_dim)。
        """
        gru_output, _ = self.market_gru(market_sequences)  # (stock_size, history_window, hidden_dim) # 所有时间步的隐藏变量
        encoded_vectors = self.across_attention(gru_output)
        return encoded_vectors

class TextAcrossAttention(nn.Module):
    """
    文本注意力机制模块
    用于对文本序列中每个文本的编码张量进行加权，学习不同文本的重要性。
    """
    def __init__(self, hidden_dim):
        """
        初始化注意力模块。
        参数：
        - hidden_dim (int): 隐藏层维度（GRU输出的张量维度）。
        """
        super(TextAcrossAttention, self).__init__()
        self.weight = nn.Parameter(torch.randn(hidden_dim, hidden_dim))  # 注意力权重矩阵
        self.softmax = nn.Softmax(dim=1)  # 归一化操作

    def forward(self, gru_output):
        """
        前向传播
        参数：
        - gru_output (torch.Tensor): GRU的输出张量，形状为 (stock_size, tweet_num, hidden_dim)。由于股票需要单支处理，故此处stock_size=1。
        返回：
        - torch.Tensor: 加权后的上下文张量，形状为 (stock_size, hidden_dim)。
        """
        # 计算注意力分数
        query = torch.mean(gru_output, dim=1, keepdim=True)  # 平均池化获取全局上下文，形状 (stock_size, 1, hidden_dim)
        attention_scores = torch.matmul(query, self.weight @ gru_output.transpose(1, 2))  # (stock_size, 1, tweet_num)
        attention_weights = self.softmax(attention_scores)  # 归一化权重，形状 (stock_size, 1, tweet_num)
        # 通过加权求和计算上下文张量
        context_vector = torch.sum(attention_weights @ gru_output, dim=1)  # (stock_size, hidden_dim)
        return context_vector

class NewsTextEncoder(nn.Module):
    """
    新闻文本编码器模块
    通过GRU和文本注意力机制处理新闻嵌入数据。
    """
    def __init__(self, embedding_dim, hidden_dim, device):
        """
        初始化新闻文本编码器。
        参数：
        - embedding_dim (int): 新闻嵌入的维度。
        - hidden_dim (int): GRU的隐藏层维度。
        - device (torch.device): 设备信息 (CPU 或 GPU)。
        """
        super(NewsTextEncoder, self).__init__()

        self.hidden_dim = hidden_dim
        self.device = device
        self.text_gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.across_attention = TextAcrossAttention(hidden_dim)

    def forward(self, text_list):
        """
        前向传播
        参数：
        - text_list (list): 时间窗口内的新闻嵌入张量数据，形状为 (stock_size, )。元素为Tensor&(num_tweet, embedding_dim)，其中 num_tweet 每个窗口不统一。
        返回：
        - encoded_vectors (torch.Tensor): 编码后的新闻特征张量，形状为 (stock_size, hidden_dim)。
        """
        encoded_vectors = []
        for text_seq in text_list:
            if text_seq.shape[0] <= 0:
                encoded_vector = torch.zeros(self.hidden_dim, dtype=torch.float32).to(self.device)
            else:
                text_seq = text_seq.unsqueeze(0)
                gru_output, _ = self.text_gru(text_seq)  # (stock_size, tweet_num, hidden_dim) # 所有时间步的隐藏变量
                encoded_vector = self.across_attention(gru_output).squeeze(0)
            assert encoded_vector.shape[0] == self.hidden_dim, "encoded_vector的形状不符合预期"
            encoded_vectors.append(encoded_vector)
        encoded_vectors = torch.stack(encoded_vectors).to(self.device)
        return encoded_vectors

class RelationWeight(nn.Module):
    """
    关系权重更新模块
    利用市场数据对图的边权重进行更新以嵌入市场的全局信息
    """
    def __init__(self, feature_dim, hidden_dim):
        super(RelationWeight, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # 输出0到1之间的权重
        )
    
    def forward(self, feature_i, feature_j):
        """
        - feature_i: 某边的节点1的市场数据
        - feature_j: 某边的节点2的市场数据
        """
        combined_features = torch.cat([feature_i, feature_j], dim=-1)
        mlp_out = self.mlp(combined_features)
        return mlp_out

class GATConvWithEdgeInteraction(MessagePassing):
    def __init__(self, input_dim, output_dim, heads=1, dropout=0.2):
        super(GATConvWithEdgeInteraction, self).__init__(aggr="add")  
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.heads = heads
        self.dropout = dropout

        # 节点特征变换
        self.node_transform = nn.Linear(input_dim, output_dim * heads, bias=False)
        # 节点注意力计算参数
        self.attn = nn.Linear(2 * output_dim * heads, 1, bias=False)
        # 边注意力计算参数
        self.edge_attn_1 = nn.Linear(input_dim, input_dim, bias=False)  # 图0与图1的边交互
        self.edge_attn_2 = nn.Linear(input_dim, input_dim, bias=False)  # 图0与图2的边交互
        # 边特征变换
        self.edge_fuse = nn.Linear(input_dim, output_dim * heads, bias=False)
        # LeakyReLU 激活函数
        self.leaky_relu = nn.LeakyReLU(0.2)
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.edge_dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_weight, edge_feat_0, edge_attr_1, edge_attr_2):
        """
        - x: [num_nodes, input_dim] 节点特征
        - edge_index: [2, num_edges] 边索引
        - edge_weight: [num_edges] 边权重
        - edge_feat_0: [edge_num_0, input_dim] 图 0 的边特征
        - edge_attr_1: [edge_num_1, input_dim] 图 1 的边特征
        - edge_attr_2: [edge_num_2, input_dim] 图 2 的边特征
        """
        # 线性变换节点特征
        x_trans = self.node_transform(x)  # [num_nodes, output_dim * heads]
        
        # 计算边交互得分
        score_1, score_2 = self.compute_edge_attention(edge_feat_0, edge_attr_1, edge_attr_2)  # [edge_num_0, edge_num_1] [edge_num_0, edge_num_2]
        # 计算融合边特征
        edge_attr_new = self.fuse_edge_features(edge_attr_0=edge_feat_0, edge_attr_1=edge_attr_1, edge_attr_2=edge_attr_2, score_1=score_1, score_2=score_2)

        # 消息传递
        return self.propagate(edge_index, x=x_trans, edge_weight=edge_weight, edge_attr=edge_attr_new)

    def compute_edge_attention(self, edge_feat_0, edge_feat_1, edge_feat_2):
        """
        计算图 0 与其他图的边交互得分
        - edge_feat_0: [edge_num_0, input_dim] 图 0 的边特征
        - edge_attr_1: [edge_num_1, input_dim] 图 1 的边特征
        - edge_attr_2: [edge_num_2, input_dim] 图 2 的边特征
        """
        # 计算交互得分矩阵
        edge_feat_0_proj_1 = self.edge_attn_1(edge_feat_0)  # [edge_num_0, input_dim]
        edge_feat_other_proj_1 = self.edge_attn_1(edge_feat_1)  # [edge_num_1, input_dim]

        edge_feat_0_proj_2 = self.edge_attn_2(edge_feat_0)  # [edge_num_0, input_dim]
        edge_feat_other_proj_2 = self.edge_attn_2(edge_feat_2)  # [edge_num_2, input_dim]

        # 计算交互得分
        score_matrix_1 = torch.matmul(edge_feat_0_proj_1, edge_feat_other_proj_1.T)  # [edge_num_0, edge_num_1]
        score_matrix_1 = self.leaky_relu(score_matrix_1)
        score_matrix_1 = F.softmax(score_matrix_1, dim=-1)  # 归一化

        score_matrix_2 = torch.matmul(edge_feat_0_proj_2, edge_feat_other_proj_2.T)  # [edge_num_0, edge_num_2]
        score_matrix_2 = self.leaky_relu(score_matrix_2)
        score_matrix_2 = F.softmax(score_matrix_2, dim=-1)  # 归一化

        return score_matrix_1, score_matrix_2  # [edge_num_0, edge_num_1] [edge_num_0, edge_num_2]

    def fuse_edge_features(self, edge_attr_0, edge_attr_1, edge_attr_2, score_1, score_2):
        """
        融合边特征
        - edge_attr_0: [edge_num_0, input_dim] 图 0 的边特征
        - edge_attr_1: [edge_num_1, input_dim] 图 1 的边特征
        - edge_attr_2: [edge_num_2, input_dim] 图 2 的边特征
        - score_1: [edge_num_0, edge_num_1] 图 0 和图 1 的交互得分
        - score_2: [edge_num_0, edge_num_2] 图 0 和图 2 的交互得分
        """
        edge_attr_1_fused = torch.matmul(score_1, edge_attr_1)  # [edge_num_0, input_dim]
        edge_attr_2_fused = torch.matmul(score_2, edge_attr_2)  # [edge_num_0, input_dim]

        # 计算最终融合边特征
        # edge_attr_new = edge_attr_0 + edge_attr_1_fused + edge_attr_2_fused  # [edge_num_0, input_dim]
        edge_attr_new = edge_attr_1_fused + edge_attr_2_fused  # [edge_num_0, input_dim] # 不添加自己的信息
        edge_attr_new = self.edge_fuse(edge_attr_new)  # [edge_num_0, output_dim * heads]
        edge_attr_new = self.edge_dropout(edge_attr_new)

        return edge_attr_new  # [edge_num_0, output_dim * heads]

    def message(self, x_i, x_j, edge_attr, edge_weight, index, ptr, size_i):
        """
        计算注意力并加权聚合
        - x_i: [num_edges, output_dim * heads] 目标节点
        - x_j: [num_edges, output_dim * heads] 源节点
        - edge_attr: [num_edges, output_dim * heads] 交互后的边特征
        - edge_weight: [num_edges] 边权重
        """
        attn_input = torch.cat([x_i, x_j], dim=-1)  # [num_edges, 2 * output_dim * heads]
        attn_score = self.leaky_relu(self.attn(attn_input))  # [num_edges, 1]
        attn_score = softmax(attn_score, index, ptr, size_i)  # [num_edges, 1]

        # 乘以边权重（如果提供）
        if edge_weight is not None:
            attn_score = attn_score * edge_weight.view(-1, 1)  # [num_edges, 1]

        attn_score = self.attn_dropout(attn_score)
        return attn_score * (x_j + edge_attr)  # [num_edges, output_dim * heads]

    def update(self, aggr_out):
        """更新节点特征"""
        return F.elu(aggr_out)
