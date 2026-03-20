#!/bin/bash
# for i in {1..10}
# do
#   for noise in {0.0,5.0,10.0}
#   do
#     for seed in {1..5}
#     do
#       task="food101"
#       task_type="classification"
#       model="latefusion_pdf"
#       batch_sz=32
#       lr=5e-05
#       weight_decay=1
#       name=$task"_"$model"_model_run_df_$i"_"pdf_bz_"$batch_sz"_lr_"$lr"_wd_"$weight_decay"_test"
#       echo $name noise: $noise seed: $seed
#       # CUDA_VISIBLE_DEVICES=5 
#       python test_pdf.py --du true --batch_sz $batch_sz --gradient_accumulation_steps 1  \
#       --savedir ./saved/$task --name $name  --data_path ./datasets/ \
#         --task $task --task_type $task_type  --model $model --num_image_embeds 3 \
#         --freeze_txt 5 --freeze_img 3   --patience 5 --dropout 0.1 --lr $lr --warmup 0.1 --max_epochs 100 --seed $seed --df true --noise $noise 
#     done
#   done
# done

# for i in {1..1}
# do
#   for noise in {0.0,1.5,3.0}
#   do
#     for seed in {1..3}
#     do
#       task="CMU_MOSEI"
#       task_type="classification"
#       model="latefusion_pdf"
#       batch_sz=16
#       lr=1e-05
#       weight_decay=1
#       name=$task"_"$model"_model_run_df_$i"_"pdf_bz_"$batch_sz"_lr_"$lr"_wd_"$weight_decay"_test"
#       echo $name noise: $noise seed: $seed
#       # CUDA_VISIBLE_DEVICES=5 
#       python test_pdf.py --du true --batch_sz $batch_sz --gradient_accumulation_steps 1  \
#       --savedir ./saved/$task --name $name  --data_path ./datasets/ \
#         --task $task --task_type $task_type  --model $model --num_image_embeds 3 \
#         --freeze_txt 5 --freeze_img 3   --patience 5 --dropout 0.1 --lr $lr --warmup 0.1 --max_epochs 100 --seed $seed --df true --noise $noise 
#     done
#   done
# done

# for i in {1..1}
# do
#   # for noise in {0.0,1.5,3.0}
#   for noise in 0.0
#   do
#     for seed in {1..1}
#     do
#       task="CMU_MOSEI"
#       task_type="acc7"
#       model="latefusion_pdf"
#       batch_sz=16
#       lr=1e-05
#       weight_decay=1
#       name=$task"_acc7_"$model"_model_run_df_$i"_"pdf_bz_"$batch_sz"_lr_"$lr"_wd_"$weight_decay"_test"
#       echo $name noise: $noise seed: $seed
#       # CUDA_VISIBLE_DEVICES=5 
#       python test_pdf_7.py --du true --batch_sz $batch_sz --gradient_accumulation_steps 1  \
#       --savedir ./saved/$task --name $name  --data_path ./datasets/ \
#         --task $task --task_type $task_type  --model $model --num_image_embeds 3 \
#         --freeze_txt 5 --freeze_img 3   --patience 5 --dropout 0.1 --lr $lr --warmup 0.1 --max_epochs 100 --seed $seed --df true --noise $noise 
#     done
#   done
# done

for i in {1..1}
do
  for noise in {0.0,1.5,3.0}
  do
    for seed in {1..3}
    do
      task="CMU_MOSEI"
      task_type="acc2"
      model="latefusion_pdf"
      batch_sz=16
      lr=1e-05
      weight_decay=1
      name=$task"_"$model"_model_run_df_$i"_"pdf_bz_"$batch_sz"_lr_"$lr"_wd_"$weight_decay"_test"
      echo $name noise: $noise seed: $seed
      # CUDA_VISIBLE_DEVICES=5 
      python test_pdf_acc2.py --du true --batch_sz $batch_sz --gradient_accumulation_steps 1  \
      --savedir ./saved/$task --name $name  --data_path ./datasets/ \
        --task $task --task_type $task_type  --model $model --num_image_embeds 3 \
        --freeze_txt 5 --freeze_img 3   --patience 5 --dropout 0.1 --lr $lr --warmup 0.1 --max_epochs 100 --seed $seed --df true --noise $noise 
    done
  done
done

# bash ./shells/batch_eval_latefusion_pdf.sh