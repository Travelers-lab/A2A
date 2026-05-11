import torch
import torch.nn.functional as F
import math


def print_shape_info(step_name, tensor, highlight_dims=None):
    """打印张量形状信息的辅助函数"""
    shape_str = " × ".join(str(d) for d in tensor.shape)
    if highlight_dims:
        highlight_str = ", ".join(f"dim{dim}={tensor.shape[dim]}" for dim in highlight_dims)
        print(f"  {step_name:40s} {shape_str:30s} (关键: {highlight_str})")
    else:
        print(f"  {step_name:40s} {shape_str}")


def visualize_attention_matrix(scores, title="Attention Scores"):
    """可视化注意力矩阵（用于小规模演示）"""
    if scores.dim() == 4 and scores.shape[0] == 1 and scores.shape[1] == 1:
        # 单头单batch
        matrix = scores[0, 0].detach().numpy()
        print(f"\n{title}:")
        print(f"  形状: {matrix.shape}")
        print("  矩阵:")
        for i in range(min(matrix.shape[0], 5)):
            row = matrix[i, :min(matrix.shape[1], 8)]
            print(f"    Q{i + 1}: " + " ".join(f"{x:6.3f}" for x in row))
        if matrix.shape[0] > 5 or matrix.shape[1] > 8:
            print("    ...")


def self_attention_demo():
    """
    演示一层自注意力中Q的维度变化
    对比预填充阶段和解码阶段
    """

    # 模型配置
    batch_size = 1
    num_heads = 12
    head_dim = 64
    hidden_dim = num_heads * head_dim  # 768

    print("=" * 80)
    print("一层自注意力计算中的Q维度变化演示")
    print("=" * 80)

    # ==================== 预填充阶段 ====================
    print("\n【阶段1: 预填充阶段 - 处理4个输入tokens】")
    print("-" * 60)

    seq_len_prefill = 4

    # 输入嵌入（4个tokens）
    print("\n1. 输入:")
    input_embeddings = torch.randn(batch_size, seq_len_prefill, hidden_dim)
    print_shape_info("  输入嵌入", input_embeddings, highlight_dims=[1])

    # 计算Q、K、V
    print("\n2. 线性投影计算Q、K、V:")

    # 模拟权重矩阵
    W_q = torch.randn(hidden_dim, hidden_dim)
    W_k = torch.randn(hidden_dim, hidden_dim)
    W_v = torch.randn(hidden_dim, hidden_dim)

    # 矩阵乘法: [1, 4, 768] @ [768, 768] = [1, 4, 768]
    Q = input_embeddings @ W_q
    K = input_embeddings @ W_k
    V = input_embeddings @ W_v

    print_shape_info("  Q (投影后)", Q, highlight_dims=[1])
    print_shape_info("  K (投影后)", K)
    print_shape_info("  V (投影后)", V)

    # 重塑为多头格式
    print("\n3. 重塑为多头格式:")
    Q = Q.reshape(batch_size, seq_len_prefill, num_heads, head_dim)
    K = K.reshape(batch_size, seq_len_prefill, num_heads, head_dim)
    V = V.reshape(batch_size, seq_len_prefill, num_heads, head_dim)

    print_shape_info("  Q (reshape后)", Q)
    print_shape_info("  K (reshape后)", K)
    print_shape_info("  V (reshape后)", V)

    # 转置以便注意力计算
    Q = Q.transpose(1, 2)  # [1, 12, 4, 64]
    K = K.transpose(1, 2)  # [1, 12, 4, 64]
    V = V.transpose(1, 2)  # [1, 12, 4, 64]

    print("\n4. 转置后（用于注意力计算）:")
    print_shape_info("  Q (转置后)", Q, highlight_dims=[2, 3])
    print_shape_info("  K (转置后)", K)
    print_shape_info("  V (转置后)", V)

    # 计算注意力分数
    print("\n5. 计算注意力分数 (Q @ K^T):")
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
    # Q: [1, 12, 4, 64]
    # K^T: [1, 12, 64, 4]
    # scores: [1, 12, 4, 4]
    print_shape_info("  scores", scores, highlight_dims=[2, 3])
    print(f"  解释: 4个查询 × 4个键 = 4×4 注意力矩阵")

    # 应用因果掩码
    print("\n6. 应用因果掩码:")
    causal_mask = torch.triu(torch.ones(seq_len_prefill, seq_len_prefill), diagonal=1).bool()
    scores_masked = scores.masked_fill(causal_mask, -float('inf'))
    print_shape_info("  scores (带掩码)", scores_masked)

    # Softmax
    attn_weights = F.softmax(scores_masked, dim=-1)
    print("\n7. Softmax得到注意力权重:")
    print_shape_info("  attention_weights", attn_weights)

    # 加权求和
    context = torch.matmul(attn_weights, V)  # [1, 12, 4, 64]
    print("\n8. 加权求和 (attention_weights @ V):")
    print_shape_info("  context", context, highlight_dims=[2])
    print(f"  解释: 4个查询 × 4个值 = 4个输出向量")

    # 转置回去
    context = context.transpose(1, 2).reshape(batch_size, seq_len_prefill, hidden_dim)
    print("\n9. 最终输出:")
    print_shape_info("  输出 (转置并reshape)", context, highlight_dims=[1])

    print("\n" + "=" * 80)
    print("\n【关键观察 - 预填充阶段】")
    print(f"  Q的维度变化: [1,4,768] → [1,12,4,64]")
    print(f"  4个查询 → 4个输出向量")
    print(f"  每个查询看到所有历史键（受因果掩码限制）")

    # ==================== 解码阶段 ====================
    print("\n" + "=" * 80)
    print("\n【阶段2: 解码阶段 - 处理单个token（第5个token）】")
    print("-" * 60)

    # 假设已有4个历史tokens的KV Cache
    print("\n1. 历史KV Cache (来自预填充):")
    history_k = torch.randn(batch_size, num_heads, 4, head_dim)
    history_v = torch.randn(batch_size, num_heads, 4, head_dim)
    print_shape_info("  history_k", history_k, highlight_dims=[2])
    print_shape_info("  history_v", history_v)

    # 当前token的嵌入
    print("\n2. 当前token输入:")
    current_embedding = torch.randn(batch_size, hidden_dim)
    print_shape_info("  当前嵌入", current_embedding, highlight_dims=[1])
    print(f"  注意: 没有序列维度！")

    # 计算当前token的Q、K、V
    print("\n3. 线性投影计算当前token的Q、K、V:")
    Q_current = current_embedding @ W_q  # [1, 768]
    K_current = current_embedding @ W_k  # [1, 768]
    V_current = current_embedding @ W_v  # [1, 768]
    print_shape_info("  Q_current (投影后)", Q_current)
    print_shape_info("  K_current (投影后)", K_current)
    print_shape_info("  V_current (投影后)", V_current)

    # 重塑为多头格式
    print("\n4. 重塑为多头格式:")
    Q_current = Q_current.reshape(batch_size, num_heads, head_dim)
    K_current = K_current.reshape(batch_size, num_heads, head_dim)
    V_current = V_current.reshape(batch_size, num_heads, head_dim)
    print_shape_info("  Q_current (reshape后)", Q_current)
    print_shape_info("  K_current (reshape后)", K_current)
    print_shape_info("  V_current (reshape后)", V_current)

    # 添加序列维度（关键步骤！）
    print("\n5. 添加序列维度 (unsqueeze):")
    Q_current = Q_current.unsqueeze(2)  # [1, 12, 1, 64]
    K_current = K_current.unsqueeze(2)  # [1, 12, 1, 64]
    V_current = V_current.unsqueeze(2)  # [1, 12, 1, 64]
    print_shape_info("  Q_current (添加序列维度后)", Q_current, highlight_dims=[2])
    print(f"  关键: 现在Q有序列维度1，代表1个查询")

    # 拼接历史和当前KV
    print("\n6. 拼接历史和当前KV:")
    K_all = torch.cat([history_k, K_current], dim=2)  # [1, 12, 5, 64]
    V_all = torch.cat([history_v, V_current], dim=2)  # [1, 12, 5, 64]
    print_shape_info("  K_all (历史+当前)", K_all, highlight_dims=[2])
    print_shape_info("  V_all (历史+当前)", V_all)
    print(f"  现在有5个键/值: 4个历史 + 1个当前")

    # 计算注意力分数
    print("\n7. 计算注意力分数 (Q_current @ K_all^T):")
    scores = torch.matmul(Q_current, K_all.transpose(-2, -1)) / math.sqrt(head_dim)
    # Q_current: [1, 12, 1, 64]
    # K_all^T: [1, 12, 64, 5]
    # scores: [1, 12, 1, 5]
    print_shape_info("  scores", scores, highlight_dims=[2, 3])
    print(f"  解释: 1个查询 × 5个键 = 1×5 注意力分数向量")

    # 可视化（小规模）
    if num_heads == 1:  # 如果只有1个头，可以可视化
        visualize_attention_matrix(scores, "解码阶段注意力分数")

    # Softmax
    attn_weights = F.softmax(scores, dim=-1)
    print("\n8. Softmax得到注意力权重:")
    print_shape_info("  attention_weights", attn_weights)
    print(f"  权重形状: 1个查询对5个历史位置的注意力分布")

    # 加权求和
    context = torch.matmul(attn_weights, V_all)  # [1, 12, 1, 64]
    print("\n9. 加权求和 (attention_weights @ V_all):")
    print_shape_info("  context", context, highlight_dims=[2])
    print(f"  解释: 1个查询 × 5个值 = 1个输出向量")

    # 移除序列维度
    context = context.squeeze(2)  # [1, 12, 64]
    print("\n10. 移除序列维度 (squeeze):")
    print_shape_info("  context (移除序列维度后)", context)

    # 合并多头
    context = context.reshape(batch_size, hidden_dim)  # [1, 768]
    print("\n11. 合并多头并reshape:")
    print_shape_info("  最终输出", context)

    print("\n" + "=" * 80)
    print("\n【关键观察 - 解码阶段】")
    print(f"  Q的维度变化: [1,768] → [1,12,64] → [1,12,1,64]")
    print(f"  1个查询 → 1个输出向量")
    print(f"  这个查询看到所有历史键 (5个: 4历史 + 1当前)")
    print(f"  关键区别: Q添加了序列维度1，而不是被广播成序列长度5")

    # ==================== 对比总结 ====================
    print("\n" + "=" * 80)
    print("\n【总结: Q维度的完整变化对比】")
    print("=" * 80)

    print("\n预填充阶段 (处理4个tokens):")
    print("  输入: [1, 4, 768]")
    print("       ↓ 投影")
    print("  Q: [1, 4, 768]")
    print("       ↓ reshape + transpose")
    print("  Q: [1, 12, 4, 64]  ← 序列维度=4")
    print("       ↓ attention")
    print("  输出: [1, 12, 4, 64]  ← 4个输出向量")

    print("\n解码阶段 (处理第5个token):")
    print("  输入: [1, 768]  ← 没有序列维度!")
    print("       ↓ 投影")
    print("  Q: [1, 768]")
    print("       ↓ reshape")
    print("  Q: [1, 12, 64]")
    print("       ↓ unsqueeze (关键步骤!)")
    print("  Q: [1, 12, 1, 64]  ← 序列维度=1")
    print("       ↓ attention (与5个键计算)")
    print("  输出: [1, 12, 1, 64]  ← 1个输出向量")
    print("       ↓ squeeze")
    print("  最终: [1, 768]")

    print("\n" + "=" * 80)
    print("\n【核心要点】")
    print("1. 预填充: 4个查询 → 4个输出 (矩阵乘法: [4,64] @ [64,4] = [4,4])")
    print("2. 解码:   1个查询 → 1个输出 (矩阵乘法: [1,64] @ [64,5] = [1,5])")
    print("3. Q在解码阶段通过unsqueeze添加序列维度，而不是广播")
    print("4. 这是向量-矩阵乘法，不是广播操作")
    print("5. 输出序列长度始终等于输入序列长度 (查询数量)")

    # 验证矩阵乘法规则
    print("\n【验证矩阵乘法规则】")
    print("解码阶段:")
    print("  Q: [1, 64]  (1个查询)")
    print("  K^T: [64, 5]  (5个键的转置)")
    print("  结果: [1, 5]  (1个查询对5个键的分数)")
    print("  这不是广播，是标准的矩阵乘法!")

    return Q, K, V, context


if __name__ == "__main__":
    self_attention_demo()