import torch
import numpy as np
import pandas as pd
import random
import logging
import os
import sys
import warnings
warnings.filterwarnings("ignore")
from model.models import StockDataset, UnifiedEncoder, MultiGraphGAT
from utils.tools import build_graph_data, top_k_trade_close, calculate_performance_metrics_bydate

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

indices_test = np.where(all_dates < '2024-01-01')[0][-1]
indices_test = indices_test - (history_window - 1)
test_data = price_data[(price_data['dt']>=all_dates[indices_test])].reset_index(drop=True)
test_idx_data = text_idx_data[(text_idx_data['dt']>=all_dates[indices_test])].reset_index(drop=True)
test_market_data = market_data[(market_data['dt']>=all_dates[indices_test])].reset_index(drop=True)

logging.info(f"test data shape: {test_data.shape}; test idx data shape: {test_idx_data.shape}; test market data shape: {test_market_data.shape}")

# 定义数据集与模型加载
price_input_dim = 5
market_input_dim = 6
price_hidden_dim = 8
market_hidden_dim = 8

test_dataset = StockDataset(test_data, test_idx_data, test_market_data, history_window, device=device, mode=1)
logging.info(f"test dataset len: {len(test_dataset)}")

stockencoder = UnifiedEncoder(price_input_dim, market_input_dim, price_hidden_dim, market_hidden_dim).to(device)
stockencoder.load_state_dict(torch.load(save_path + '/best_encoder.pth', map_location=device))
model = MultiGraphGAT(price_hidden_dim, market_hidden_dim, 64, 32).to(device)
model.load_state_dict(torch.load(save_path + '/best_model.pth', map_location=device))

# 模型测试
logging.info('Testing Begin...')
all_label = []
all_output = []
all_kdcode = []
all_dt = []
threshold = 0.7
industry_matrix = torch.tensor(industry_matrix, dtype=torch.float32).to(device)
stockencoder.eval()
model.eval()
with torch.no_grad():
    test_seq = list(range(len(test_dataset)))
    for i in range(len(test_seq)):
        text_matrix, price_sequences, label_sequences, close_sequences, market_sequences, kdcode_sequences, dt_sequences = test_dataset[test_seq[i]]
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
        all_kdcode.extend(kdcode_sequences)
        all_dt.extend(dt_sequences)
    
result_dict={
    'kdcode': all_kdcode,
    'dt': all_dt,
    'prediction': all_output,
    'label': all_label
}
result_df = pd.DataFrame(result_dict)
result_df.to_csv(save_path + '/result_df_all.csv', index=False)

# 模型评估
result_df['label'] = result_df.groupby('kdcode')['label'].shift(-1) # 注意买入卖出使用的是下期收益率
result_df['prediction'] = result_df.groupby('kdcode')['prediction'].shift(-1)
result_df = result_df.dropna(subset=["label"])
result_df = result_df.sort_values(['kdcode', 'dt'])
result_df = result_df.reset_index(drop=True)

normal_data = pd.read_csv(f'./data/newdata/{filetype}/stockdata_zp_normal.csv')
normal_data = normal_data[normal_data['dt'] >= '2024-01-01'].reset_index(drop=True)
normal_data = normal_data[['kdcode', 'dt', 'close']]

merge_df = pd.merge(left=result_df, right=normal_data, on=['kdcode', 'dt'], how='inner')
daily_return_df = top_k_trade_close(merge_df)
metrics_df = calculate_performance_metrics_bydate(daily_return_df)
logging.info(f'Test Metrics:\n{metrics_df }')
logging.info('Testing Over...')