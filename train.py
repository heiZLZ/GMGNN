import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import logging
import os
import sys
from model.models import StockDataset, UnifiedEncoder, MultiGraphGAT
from utils.tools import build_graph_data
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr

current_directory = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_directory)

logging.basicConfig(
    stream=sys.stdout,  # 输出到控制台
    level=logging.INFO,  # 设置日志级别为 INFO
    format='%(asctime)s - %(levelname)s - %(message)s'  # 设置日志格式
)

# 设定随机种子
seed = 985
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True

filetype = 'hs300'
# filetype = 'zz500'
logging.info(f"filetype: {filetype}...")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
logging.info(f"device: {device}")
save_path = f'./save_models/{filetype}'

# 加载数据
price_data = pd.read_csv(f"./data/newdata/{filetype}/stockdata_zp_minmax.csv")  # 股票价格数据
text_idx_data = pd.read_csv(f"./data/newdata/{filetype}/textidx_zp_minmax.csv")  # 文本标识数据
market_data = pd.read_csv(f"./data/newdata/{filetype}/marketdata_zp_minmax.csv")  # 股票市场数据
industry_matrix = pd.read_pickle(f"./data/newdata/{filetype}/industry.pkl") # 行业关系矩阵

# 划分数据
history_window = 7
logging.info(f"history window: {history_window}")
all_dates = price_data['dt'].unique()

train_data = price_data[price_data['dt']<='2022-12-31'].reset_index(drop=True)
train_idx_data = text_idx_data[text_idx_data['dt']<='2022-12-31'].reset_index(drop=True)
train_market_data = market_data[market_data['dt']<='2022-12-31'].reset_index(drop=True)

indices_val = np.where(all_dates < '2023-01-01')[0][-1]
indices_val = indices_val - (history_window - 1)
valid_data = price_data[(price_data['dt']>=all_dates[indices_val]) & (price_data['dt']<='2023-12-31')].reset_index(drop=True)
valid_idx_data = text_idx_data[(text_idx_data['dt']>=all_dates[indices_val]) & (text_idx_data['dt']<='2023-12-31')].reset_index(drop=True)
valid_market_data = market_data[(market_data['dt']>=all_dates[indices_val]) & (market_data['dt']<='2023-12-31')].reset_index(drop=True)

logging.info(f"train data shape: {train_data.shape}; train idx data shape: {train_idx_data.shape}; train market data shape: {train_market_data.shape}")
logging.info(f"valid data shape: {valid_data.shape}; valid idx data shape: {valid_idx_data.shape}; valid market data shape: {valid_market_data.shape}")

# 定义数据集与模型
price_input_dim = 5
market_input_dim = 6
price_hidden_dim = 8
market_hidden_dim = 8

train_dataset = StockDataset(train_data, train_idx_data, train_market_data, history_window, device=device)
valid_dataset = StockDataset(valid_data, valid_idx_data, valid_market_data, history_window, device=device)
logging.info(f"train dataset len: {len(train_dataset)}")
logging.info(f"valid dataset len: {len(valid_dataset)}")

stockencoder = UnifiedEncoder(price_input_dim, market_input_dim, price_hidden_dim, market_hidden_dim).to(device)
model = MultiGraphGAT(price_hidden_dim, market_hidden_dim, 64, 32).to(device)
optimizer = torch.optim.Adam(
    list(stockencoder.parameters()) + list(model.parameters()), 
    lr = 0.0002
)
criterion = nn.MSELoss()

# 模型训练
best_val_ic = -100.0 # 最佳验证ic
max_epochs = 40 # 最大训练次数
threshold = 0.7 # 相关系数阈值
batch_size = 16
early_stop = 15 # 早停阈值
mark_stop = 0 # 早停标志
industry_matrix = torch.tensor(industry_matrix, dtype=torch.float32).to(device)
total_loss = []
for epoch in range(max_epochs):
    stockencoder.train()
    model.train()
    train_seq = list(range(len(train_dataset)))
    random.shuffle(train_seq)
    batch_loss = 0.0
    epoch_loss = []
    for i in range(len(train_seq)):
        text_matrix, price_sequences, label_sequences, close_sequences, market_sequences, _, _ = train_dataset[train_seq[i]]
        # 对价格序列和文本序列进行编码
        price_encoded, market_encoded = stockencoder(price_sequences, market_sequences)
        node_features = price_encoded # (stock_size, input_dim)
        # 利用历史窗口的close序列计算关系矩阵并得到close关系图数据
        close_matrix = torch.corrcoef(close_sequences)
        close_matrix = torch.where(torch.abs(close_matrix) >= threshold, close_matrix, torch.tensor(0.0, device=close_matrix.device))
        edge_index_close, edge_weight_close, edge_attr_close = build_graph_data(node_features, close_matrix)
        # 利用行业关系矩阵得到行业关系图数据
        edge_index_industry, edge_weight_industry, edge_attr_industry = build_graph_data(node_features, industry_matrix)
        # 利用历史窗口的文本出现次数计算关系矩阵并得到文本关系图数据
        edge_index_text, edge_weight_text, edge_attr_text = build_graph_data(node_features, text_matrix)

        output = model(node_features, market_encoded, 
                edge_index_close, edge_weight_close, edge_attr_close, 
                edge_index_industry, edge_weight_industry, edge_attr_industry,
                edge_index_text, edge_weight_text, edge_attr_text).squeeze() # [stock_size,]
        
        loss = criterion(output, label_sequences)
        batch_loss = batch_loss + loss.item()
        epoch_loss.append(loss.item())
        loss.backward()

        if (i + 1) % batch_size == 0:
            batch_loss = batch_loss / batch_size
            logging.info(f"Train | Batch {i + 1}/{len(train_seq)} | Batch Loss: {batch_loss:.6f}")
            optimizer.step()
            optimizer.zero_grad()
            batch_loss = 0.0
        
    # 最后一个不规则batch的参数更新
    optimizer.step()
    optimizer.zero_grad()

    total_loss.append(np.array(epoch_loss))
    logging.info(f"Train | Epoch {epoch+1}/{max_epochs} | Epoch Loss: {total_loss[-1].mean():.6f}")
    
    all_label = []
    all_output = []
    stockencoder.eval()
    model.eval()
    with torch.no_grad():
        valid_seq = list(range(len(valid_dataset)))
        for i in range(len(valid_seq)):
            text_matrix, price_sequences, label_sequences, close_sequences, market_sequences, _, _ = valid_dataset[valid_seq[i]]
            # 对价格序列和文本序列进行编码
            price_encoded, market_encoded = stockencoder(price_sequences, market_sequences)
            node_features = price_encoded # (stock_size, input_dim)
            # 利用历史窗口的close序列计算关系矩阵并得到close关系图数据
            close_matrix = torch.corrcoef(close_sequences)
            close_matrix = torch.where(torch.abs(close_matrix) >= threshold, close_matrix, torch.tensor(0.0, device=close_matrix.device))
            edge_index_close, edge_weight_close, edge_attr_close = build_graph_data(node_features, close_matrix)
            # 利用行业关系矩阵得到行业关系图数据
            edge_index_industry, edge_weight_industry, edge_attr_industry = build_graph_data(node_features, industry_matrix)
            # 利用历史窗口的文本出现次数计算关系矩阵并得到文本关系图数据
            edge_index_text, edge_weight_text, edge_attr_text = build_graph_data(node_features, text_matrix)

            output = model(node_features, market_encoded, 
                    edge_index_close, edge_weight_close, edge_attr_close, 
                    edge_index_industry, edge_weight_industry, edge_attr_industry,
                    edge_index_text, edge_weight_text, edge_attr_text).squeeze() # [stock_size,]
            
            all_output.extend(output.cpu().numpy())
            all_label.extend(label_sequences.cpu().numpy())
            
    all_label = np.array(all_label)
    all_output = np.array(all_output)
    mse = mean_squared_error(all_label, all_output)
    mae = mean_absolute_error(all_label, all_output)
    ic = np.corrcoef(all_label, all_output)[0, 1]
    rank_ic, _ = spearmanr(all_label, all_output)

    icir = ic / np.std(all_label)
    rank_icir = rank_ic / np.std(all_label)

    val_metrics = {
        "mse": mse,
        "mae": mae,
        "ic": ic,
        "icir": icir,
        "rank_ic": rank_ic,
        "rank_icir": rank_icir,
    }

    logging.info(f"Valid | MSE: {val_metrics['mse']:.6f} | MAE: {val_metrics['mae']:.6f} | IC: {val_metrics['ic']:.4f} | ICIR: {val_metrics['icir']:.3f} | RankIC: {val_metrics['rank_ic']:.4f} | RankICIR: {val_metrics['rank_icir']:.3f}")

    if val_metrics["ic"] > best_val_ic:
        mark_stop = 0 # 重置早停
        best_val_ic = val_metrics["ic"]
        torch.save(stockencoder.state_dict(), save_path + '/best_encoder.pth')
        torch.save(model.state_dict(), save_path + '/best_model.pth')
        logging.info(f"Best Encoder & Model Updated at Epoch {epoch + 1} & Best Valid IC: {best_val_ic}")
    else:
        mark_stop = mark_stop + 1
        logging.info(f"No Update in Epoch {epoch + 1} & Mark Stop: {mark_stop}")
    
    if mark_stop >= early_stop:
        logging.info(f"Early Stop in Epoch {epoch + 1}")
        break

torch.save(stockencoder.state_dict(), save_path + '/last_encoder.pth')
torch.save(model.state_dict(), save_path + '/last_model.pth')
logging.info(f"Last Encoder & Model Saved at Epoch {epoch + 1}")
np.savetxt(save_path + '/total_loss.txt', np.array(total_loss), delimiter=' ') # 保存所有的训练loss方便绘图
logging.info(f"Train Encoder & Model Over !!!")