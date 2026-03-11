# import transformers
# import os
# from datasets import load_dataset
# import copy
# from collections import OrderedDict
# import torch
# from peft import (
#     get_peft_model_state_dict,
#     set_peft_model_state_dict,
# )
#  # 用于计算 FLOPs
# import time
# class GeneralClient:
#     def __init__(self, client_id, model, data_path, output_dir):
#         self.client_id = client_id
#         self.model = model
#         self.local_data_path = os.path.join(data_path, "local_training_{}.json".format(self.client_id))
#         self.local_data = load_dataset("json", data_files=self.local_data_path)
#         self.output_dir = output_dir
#         self.local_output_dir = os.path.join(self.output_dir, "trainer_saved", "local_output_{}".format(self.client_id))

#     def preprare_local_dataset(self, generate_and_tokenize_prompt, local_val_set_size):
#         if local_val_set_size > 0:
#             local_train_val = self.local_data["train"].train_test_split(
#                 test_size=local_val_set_size, shuffle=True,
#             )
#             self.local_train_dataset = (
#                 local_train_val["train"].shuffle().map(generate_and_tokenize_prompt)
#             )
#             self.local_train_dataset = [dp for dp in self.local_train_dataset if dp is not None]
#             self.local_eval_dataset = (
#                 local_train_val["test"].shuffle().map(generate_and_tokenize_prompt)
#             )
#             self.local_eval_dataset = [dp for dp in self.local_eval_dataset if dp is not None]
#         else:
#             self.local_train_dataset = self.local_data["train"].shuffle().map(generate_and_tokenize_prompt)
#             self.local_train_dataset = [dp for dp in self.local_train_dataset if dp is not None]
#             self.local_eval_dataset = None
#         self.local_val_set_size = local_val_set_size
#     def build_local_trainer(self,
#                             tokenizer,
#                             local_micro_batch_size,
#                             gradient_accumulation_steps,
#                             local_num_epochs,
#                             local_learning_rate,
#                             group_by_length,
#                             ddp,miu):
#         self.train_args = transformers.TrainingArguments(
#             per_device_train_batch_size=local_micro_batch_size,
#             gradient_accumulation_steps=gradient_accumulation_steps,
#             warmup_steps=0,
#             num_train_epochs=local_num_epochs,
#             learning_rate=local_learning_rate,
#             fp16=True,
#             logging_steps=1,
#             #optim="adamw_torch",
#             save_strategy="steps",
#             eval_steps=200 if self.local_val_set_size > 0 else None,
#             save_steps=5000000,
#             output_dir=self.local_output_dir,
#             save_total_limit=1,
#             load_best_model_at_end=True if self.local_val_set_size > 0 else False,
#             ddp_find_unused_parameters=False if ddp else None,
#             group_by_length=group_by_length,
#             dataloader_drop_last=False
        
#         )

#         # 自定义优化器，只对 LoRA 可训练参数应用 L2 正则化
#         # lora_params = [p for n, p in self.model.named_parameters() if "lora" in n.lower() and p.requires_grad]
#         # param_groups = [
#         #     {"params": lora_params, "weight_decay": self.train_args.weight_decay},
#         # ]
#         params = [p for _, p in self.model.named_parameters()]
#         optimizer = torch.optim.Adam(params , lr=local_learning_rate,weight_decay=0)
#         # optimizer = torch.optim.SGD(param_groups, lr=local_learning_rate)

#         class CustomTrainer(transformers.Trainer):
#             def training_step(self, model, inputs,m):

#                 loss = super().training_step(model, inputs)
#                 # if miu!=0:
#                 #     l2_reg = torch.tensor(0., requires_grad=True).to(model.device)
#                 #     for param in lora_params:
#                 #         l2_reg = l2_reg + torch.norm(param, p=2) ** 2
#                 # # 添加正则化项到损失中
#                 #     loss = loss + 0.5 * miu * l2_reg
#                 # 计算 L2 正则化损失
                
#                 return loss
#             def training_epoch_end(self, outputs):
#                 self.scaler.step(self.optimizer)  # 更新优化器
#                 self.scaler.update()  # 更新 GradScaler
                
#         self.local_trainer = CustomTrainer(model=self.model,
#                                            train_dataset=self.local_train_dataset,
#                                            eval_dataset=self.local_eval_dataset,
#                                            args=self.train_args,
#                                            data_collator=transformers.DataCollatorForSeq2Seq(
#                                                tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
#                                            ),
#                                            optimizers=(optimizer, None)
#                                            )

#     def initiate_local_training(self):
#         self.model.config.use_cache = False
#         self.params_dict_old = copy.deepcopy(
#             OrderedDict((name, param.detach()) for name, param in self.model.named_parameters() if
#                         "default" in name))
#         self.params_dict_new = OrderedDict((name, param.detach()) for name, param in self.model.named_parameters() if
#                                            "default" in name)
#         self.model.state_dict = (
#             lambda instance, *_, **__: get_peft_model_state_dict(
#                 instance, self.params_dict_new, "default"
#             )
#         ).__get__(self.model, type(self.model))

#     def train(self):
#         start_time=time.time()
#         self.local_trainer.train()
#         end_time=time.time()
#         training_time = end_time - start_time
#         with open("log_uvar.txt", 'a') as f:
#             f.write(f"Client {self.client_id} training time: {training_time} seconds\n")

#     # def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set):
#     #     local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)
#     #     new_adapter_weight = self.model.state_dict()
#     #     single_output_dir = os.path.join(self.output_dir, str(epoch), "local_output_{}".format(self.client_id))
#     #     os.makedirs(single_output_dir, exist_ok=True)
#     #     torch.save(new_adapter_weight, single_output_dir + "/pytorch_model.bin")

#     #     older_adapter_weight = get_peft_model_state_dict(self.model, self.params_dict_old, "default")
#     #     set_peft_model_state_dict(self.model, older_adapter_weight, "default")
#     #     previously_selected_clients_set = previously_selected_clients_set | set({self.client_id})
#     #     last_client_id = self.client_id 

#     #     return self.model, local_dataset_len_dict, previously_selected_clients_set, last_client_id

#     def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set):
#         local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)
#         # Save full model state_dict
#         new_model_weight = self.model.state_dict()
#         single_output_dir = os.path.join(self.output_dir, str(epoch), "local_output_{}".format(self.client_id))
#         os.makedirs(single_output_dir, exist_ok=True)
#         torch.save(new_model_weight, os.path.join(single_output_dir, "pytorch_model.bin"))

#         # Restore old weights (for federated learning)
#         self.model.load_state_dict(self.params_dict_old)
#         previously_selected_clients_set = previously_selected_clients_set | set({self.client_id})
#         last_client_id = self.client_id

#         return self.model, local_dataset_len_dict, previously_selected_clients_set, last_client_id
import transformers
import os
from datasets import load_dataset
import copy
from collections import OrderedDict
import torch
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
 # 用于计算 FLOPs
import time
class GeneralClient:
    def __init__(self, client_id, model, data_path, output_dir):
        self.client_id = client_id
        self.model = model
        self.output_dir = output_dir
        self.local_output_dir = os.path.join(self.output_dir, "trainer_saved", "local_output_{}".format(self.client_id))
        
        # 检查data_path是否是文件还是目录
        if os.path.isfile(data_path):
            # 如果是文件，直接使用该文件
            self.local_data_path = data_path
            self.local_data = load_dataset("json", data_files=self.local_data_path)
        else:
            # 如果是目录，检查是否是fed_math目录
            if os.path.basename(data_path) == "fed_math":
                # fed_math目录使用{client_id+1}.json格式（因为client_id从0开始，但文件从1开始）
                self.local_data_path = os.path.join(data_path, "{}.json".format(self.client_id + 1))
            else:
                # 其他目录使用原来的逻辑
                self.local_data_path = os.path.join(data_path, "local_training_{}.json".format(self.client_id))
            self.local_data = load_dataset("json", data_files=self.local_data_path)

    def preprare_local_dataset(self, generate_and_tokenize_prompt, local_val_set_size):
        if local_val_set_size > 0:
            local_train_val = self.local_data["train"].train_test_split(
                test_size=local_val_set_size, shuffle=True,
            )
            self.local_train_dataset = (
                local_train_val["train"].shuffle().map(generate_and_tokenize_prompt)
            )
            self.local_train_dataset = [dp for dp in self.local_train_dataset if dp is not None]
            self.local_eval_dataset = (
                local_train_val["test"].shuffle().map(generate_and_tokenize_prompt)
            )
            self.local_eval_dataset = [dp for dp in self.local_eval_dataset if dp is not None]
        else:
            self.local_train_dataset = self.local_data["train"].shuffle().map(generate_and_tokenize_prompt)
            self.local_train_dataset = [dp for dp in self.local_train_dataset if dp is not None]
            self.local_eval_dataset = None
        self.local_val_set_size = local_val_set_size
    def build_local_trainer(self,
                            tokenizer,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            local_num_epochs,
                            local_learning_rate,
                            group_by_length,
                            ddp,miu):
        self.train_args = transformers.TrainingArguments(
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=local_num_epochs,
            learning_rate=local_learning_rate,
            fp16=True,
            logging_steps=1,
            #optim="adamw_torch",
            save_strategy="steps",
            eval_steps=200 if self.local_val_set_size > 0 else None,
            save_steps=5000000,
            output_dir=self.local_output_dir,
            save_total_limit=1,
            load_best_model_at_end=True if self.local_val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            dataloader_drop_last=False
        
        )

        # 自定义优化器，只对 LoRA 可训练参数应用 L2 正则化
        lora_params = [p for n, p in self.model.named_parameters() if "lora" in n.lower() and p.requires_grad]
        param_groups = [
            {"params": lora_params, "weight_decay": self.train_args.weight_decay},
        ]
        optimizer = torch.optim.Adam(param_groups, lr=local_learning_rate,weight_decay=miu)
        # optimizer = torch.optim.SGD(param_groups, lr=local_learning_rate)

        class CustomTrainer(transformers.Trainer):
            def training_step(self, model, inputs,m):

                loss = super().training_step(model, inputs)
                # if miu!=0:
                #     l2_reg = torch.tensor(0., requires_grad=True).to(model.device)
                #     for param in lora_params:
                #         l2_reg = l2_reg + torch.norm(param, p=2) ** 2
                # # 添加正则化项到损失中
                #     loss = loss + 0.5 * miu * l2_reg
                # 计算 L2 正则化损失
                
                return loss
            # def training_epoch_end(self, outputs):
            #     self.scaler.step(self.optimizer)  # 更新优化器
            #     self.scaler.update()  # 更新 GradScaler
                
        # Custom data collator to ensure proper label handling
        class CustomDataCollator:
            def __init__(self, tokenizer):
                self.tokenizer = tokenizer
                
            def __call__(self, features):
                # Extract input_ids, labels, and attention_mask
                input_ids = [f["input_ids"] for f in features]
                
                # 检查labels是否存在，如果不存在则从input_ids创建
                labels = []
                for f in features:
                    if "labels" in f:
                        labels.append(f["labels"])
                    else:
                        # 如果labels不存在，使用input_ids作为labels
                        labels.append(f["input_ids"].copy())
                        print("警告: 样本缺少labels，使用input_ids作为labels")
                
                attention_mask = [f.get("attention_mask", [1] * len(ids)) for ids, f in zip(input_ids, features)]
                
                # Convert to tensors
                input_ids = [torch.tensor(ids, dtype=torch.long) for ids in input_ids]
                labels = [torch.tensor(lbl, dtype=torch.long) for lbl in labels]
                attention_mask = [torch.tensor(att, dtype=torch.long) for att in attention_mask]
                
                # Pad sequences
                input_ids = torch.nn.utils.rnn.pad_sequence(
                    input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
                )
                labels = torch.nn.utils.rnn.pad_sequence(
                    labels, batch_first=True, padding_value=-100  # Use -100 for padding in labels
                )
                attention_mask = torch.nn.utils.rnn.pad_sequence(
                    attention_mask, batch_first=True, padding_value=0
                )
                
                return {
                    "input_ids": input_ids,
                    "labels": labels,
                    "attention_mask": attention_mask,
                }
        
        self.local_trainer = CustomTrainer(
            model=self.model,
            train_dataset=self.local_train_dataset,
            eval_dataset=self.local_eval_dataset,
            args=self.train_args,
            data_collator=CustomDataCollator(tokenizer),
            optimizers=(optimizer, None),
        )

    def initiate_local_training(self):
        self.model.config.use_cache = False
        self.params_dict_old = copy.deepcopy(
            OrderedDict((name, param.detach()) for name, param in self.model.named_parameters() if
                        "default" in name))
        self.params_dict_new = OrderedDict((name, param.detach()) for name, param in self.model.named_parameters() if
                                           "default" in name)
        self.model.state_dict = (
            lambda instance, *_, **__: get_peft_model_state_dict(
                instance, self.params_dict_new, "default"
            )
        ).__get__(self.model, type(self.model))

    def train(self):
        start_time=time.time()
        self.local_trainer.train()
        end_time=time.time()
        training_time = end_time - start_time
        with open("log_uvar.txt", 'a') as f:
            f.write(f"Client {self.client_id} training time: {training_time} seconds\n")

    def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set):
        local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)
        new_adapter_weight = self.model.state_dict()
        single_output_dir = os.path.join(self.output_dir, str(epoch), "local_output_{}".format(self.client_id))
        os.makedirs(single_output_dir, exist_ok=True)
        torch.save(new_adapter_weight, single_output_dir + "/pytorch_model.bin")

        older_adapter_weight = get_peft_model_state_dict(self.model, self.params_dict_old, "default")
        set_peft_model_state_dict(self.model, older_adapter_weight, "default")
        previously_selected_clients_set = previously_selected_clients_set | set({self.client_id})
        last_client_id = self.client_id 

        return self.model, local_dataset_len_dict, previously_selected_clients_set, last_client_id