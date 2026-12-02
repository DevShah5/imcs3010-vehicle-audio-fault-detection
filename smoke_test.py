"""Load each bundled trained model and classify one bundled WAV per operating state."""
from pathlib import Path
from final_vehicle_demo import predict_one
root=Path(__file__).resolve().parent
cases={'idle':'idle_normal_1.wav','startup':'startup_normal_1.wav','brakes':'brakes_normal_1.wav'}
for state,filename in cases.items():
    result=predict_one(root/'final_models',state,root/'demo_examples'/filename)
    print(f'{state:8} | {filename:24} | {result["result"]:34} | fault-like score {result["fault_like_score"]:.4f}')
print('Three model loads and predictions completed. These are functionality checks, not accuracy estimates.')
