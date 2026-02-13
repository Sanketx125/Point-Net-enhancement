# 1. Create training directory and save all files
mkdir D:\model\new\training

# 2. Save the 5 files above into D:\model\new\training\
#    - dataset.py
#    - model.py
#    - losses.py
#    - train.py
#    - evaluate.py

# 3. Install remaining dependencies
pip install tensorboard

# 4. Verify GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 5. TRAIN (runs ~8-15 hours on T1000)
cd D:\model\new\training
python train.py

# 6. Monitor in separate terminal
tensorboard --logdir D:\model\new\logs

# 7. After training completes
python evaluate.py