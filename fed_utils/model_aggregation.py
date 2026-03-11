from peft import (
    set_peft_model_state_dict,
)
import torch
import os
from torch.nn.functional import normalize
from torch.nn import ZeroPad2d
import torch.nn.functional as F


import torch
import os
from torch.nn.functional import cosine_similarity


import torch
import os
from torch.nn.functional import cosine_similarity


def Get_cos_sim(selected_clients_set, output_dir, epoch):
    # 用于存储所有客户端的 LoRA 矩阵
    lora_matrices = []
    for k, client_id in enumerate(selected_clients_set):
        single_output_dir = os.path.join(output_dir, str(epoch), "local_output_{}".format(client_id),
                                         "pytorch_model.bin")
        try:
            single_weights = torch.load(single_output_dir, map_location='cpu')
            # 忽略大小写查找 LoRA 矩阵
            lora_matrix_A = [single_weights[key] for key in single_weights if 'lora_a' in key.lower()]
            lora_matrix_B = [single_weights[key] for key in single_weights if 'lora_b' in key.lower()]
            if not lora_matrix_A or not lora_matrix_B:
                print(f"No LoRA matrices found for client {client_id}")
                lora_matrices.append([])  # Append empty list to maintain client index
                continue
            # 确保 A 和 B 矩阵数量一致
            if len(lora_matrix_A) != len(lora_matrix_B):
                print(f"Number of LoRA A and B matrices mismatch for client {client_id}")
                lora_matrices.append([])
                continue
            # 检查 A 和 B 矩阵对应元素的尺寸是否一致
            valid_lora_matrix = []
            for a, b in zip(lora_matrix_A, lora_matrix_B):
                if a.shape[0] == b.shape[1]:
                    
                    # 调用 t() 方法得到转置后的张量
                    valid_lora_matrix.append(torch.mm(b , a))
                else:
                    print(f"Shape mismatch between LoRA A and B matrices for client {client_id}: {a.shape} vs {b.shape}")
            if not valid_lora_matrix:
                print(f"No valid LoRA matrices after shape check for client {client_id}")
                lora_matrices.append([])
            else:
                lora_matrices.append(valid_lora_matrix)
        except Exception as e:
            print(f"Error loading weights from {single_output_dir}: {e}")
            lora_matrices.append([])  # Append empty list to maintain client index

    num_clients = len(selected_clients_set)
    # 初始化余弦相似度矩阵
    matrix = torch.zeros((num_clients, num_clients))

    # 计算余弦相似度矩阵
    for i in range(num_clients):
        for j in range(num_clients):
            if not lora_matrices[i] or not lora_matrices[j]:
                matrix[i, j] = 0.0  # Handle cases where LoRA matrices are empty
                continue
            try:
                # 计算总的更新量
                total_update_i = torch.cat([matrix.flatten() for matrix in lora_matrices[i] if matrix.numel() > 0])
                total_update_j = torch.cat([matrix.flatten() for matrix in lora_matrices[j] if matrix.numel() > 0])

                # 检查更新量是否为空
                if total_update_i.numel() == 0 or total_update_j.numel() == 0:
                    matrix[i, j] = 0.0
                    continue

                # 确保维度一致
                if total_update_i.shape != total_update_j.shape:
                    print(f"Shape mismatch between client {i} ({total_update_i.shape}) and client {j} ({total_update_j.shape})")
                    matrix[i, j] = 0.0
                    continue

                # 计算余弦相似度
                similarity = cosine_similarity(total_update_i.unsqueeze(0), total_update_j.unsqueeze(0), dim=1)
                matrix[i, j] = similarity.item()  # Extract scalar value
            except Exception as e:
                print(f"Error computing cosine similarity for clients {i} and {j}: {e}")
                matrix[i, j] = 0.0

    return matrix

def FedAvg(model, selected_clients_set, output_dir, local_dataset_len_dict, epoch, stacking, lora_r, heter, local_ranks, zero_padding, full,cos):
    if cos:
        # 计算余弦相似度矩阵
        cos_sim_matrix = Get_cos_sim( selected_clients_set, output_dir, epoch)
        # 计算每行的和并归一化作为权重
        row_sums = cos_sim_matrix.sum(dim=1)-1
        weights_array = normalize(row_sums.unsqueeze(0), p=1, dim=1).squeeze(0)
    else:
        weights_array = normalize(
            torch.tensor([local_dataset_len_dict[client_id] for client_id in selected_clients_set],
                         dtype=torch.float32),
            p=1, dim=0)

    print("Weights:", weights_array)
    for k, client_id in enumerate(selected_clients_set):
        single_output_dir = os.path.join(output_dir, str(epoch), "local_output_{}".format(client_id),
                                         "pytorch_model.bin")
        single_weights = torch.load(single_output_dir, map_location = 'cpu')
        #print(single_weights)
        #print("y")
        x = 0
        if full:
            if k == 0:
                weighted_single_weights = single_weights
                for key in weighted_single_weights.keys():
                    weighted_single_weights[key] = weighted_single_weights[key] * (weights_array[k])
            else:
                for key in single_weights.keys():
                    weighted_single_weights[key] += single_weights[key] * (weights_array[k])
            
        else:
            if stacking:
                if zero_padding:
                    max_lora = max(local_ranks)
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            if single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, 0, 0, max_lora-local_ranks[client_id]))
                                weighted_single_weights[key] = pad(weighted_single_weights[key]) * (weights_array[k])
                            elif single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, max_lora-local_ranks[client_id], 0, 0))
                                weighted_single_weights[key] = pad(weighted_single_weights[key]) * (weights_array[k])
                    else:
                        for key in single_weights.keys():
                            #print(single_weights[key].shape)
                            if single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, 0, 0, max_lora-local_ranks[client_id]))
                                single_weights[key] = pad(single_weights[key]) * (weights_array[k])
                                weighted_single_weights[key] += single_weights[key]
                            elif single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, max_lora-local_ranks[client_id], 0, 0))
                                single_weights[key] = pad(single_weights[key]) * (weights_array[k])
                                #print(single_weights[key][255,32])
                                weighted_single_weights[key] += single_weights[key]
                        
                else:
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            #weighted_single_weights[key] = weighted_single_weights[key] * (weights_array[k])
                            #print(weighted_single_weights[key].shape)
                            if heter:
                                x += 1
                                if weighted_single_weights[key].shape[0] == local_ranks[client_id]:
                                    weighted_single_weights[key] = weighted_single_weights[key] * (weights_array[k] * 1)
                            else:
                                if weighted_single_weights[key].shape[0] == lora_r:
                                    weighted_single_weights[key] = weighted_single_weights[key] * (weights_array[k] * 1)

                    else:
                        for key in single_weights.keys():
                            if heter:
                                x += 1
                                if single_weights[key].shape[0] == local_ranks[client_id]:
                                    new = [weighted_single_weights[key], single_weights[key] * (weights_array[k]) * 1]
                                    weighted_single_weights[key] = torch.cat(new, dim=0)
                            else:
                                if single_weights[key].shape[0] == lora_r:
                                    new = [weighted_single_weights[key], single_weights[key] * (weights_array[k]) * 1]
                                    weighted_single_weights[key] = torch.cat(new, dim=0)
                            
                            if heter:
                                if single_weights[key].shape[1] == local_ranks[client_id]:
                                    new = [weighted_single_weights[key], single_weights[key]]#  * (weights_array[k])]
                                    weighted_single_weights[key] = torch.cat(new, dim=1)
                            else:
                                if single_weights[key].shape[1] == lora_r:
                                    new = [weighted_single_weights[key], single_weights[key]]#  * (weights_array[k])]
                                    weighted_single_weights[key] = torch.cat(new, dim=1)

            else:
                if zero_padding:
                    max_lora = max(local_ranks)
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            if single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, 0, 0, max_lora-local_ranks[client_id]))
                                weighted_single_weights[key] = pad(weighted_single_weights[key]) * (weights_array[k])
                            elif single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, max_lora-local_ranks[client_id], 0, 0))
                                weighted_single_weights[key] = pad(weighted_single_weights[key]) * (weights_array[k])
                    else:
                        for key in single_weights.keys():
                            #print(single_weights[key].shape)
                            if single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, 0, 0, max_lora-local_ranks[client_id]))
                                single_weights[key] = pad(single_weights[key]) * (weights_array[k])
                                weighted_single_weights[key] += single_weights[key]
                            elif single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, max_lora-local_ranks[client_id], 0, 0))
                                single_weights[key] = pad(single_weights[key]) * (weights_array[k])
                                #print(single_weights[key][255,32])
                                weighted_single_weights[key] += single_weights[key]
                else:
                    if k == 0:
                        weighted_single_weights = {key: single_weights[key] * (weights_array[k]) for key in
                                            single_weights.keys()}
                    else:
                        weighted_sindgle_weights = {key: weighted_single_weights[key] + single_weights[key] * (weights_array[k])
                                            for key in
                                            single_weights.keys()}


    if stacking:
        torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "adapter_model.bin"))
        return model
    elif full:
        torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "pytorch_model.bin"))
        model.load_state_dict(weighted_single_weights)
        return model
    else:
        set_peft_model_state_dict(model, weighted_single_weights, "default")
        return model
    

#test
