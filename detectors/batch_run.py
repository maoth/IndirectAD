import os
import json

output_file = 'output_result.txt'
num_runs = 10  # specify the number of runs

with open(output_file, 'w') as f:
    for i in range(2):
        for j in range(2):
            for k in range(num_runs):
                input_file=str((i+1)*5)+'_'+str(k)
                if j==0:
                    input_file=input_file+'r'
                if j==1:
                    input_file=input_file+'c'
                command = f'python -u attack_detection.py {input_file}'
                os.system(command)
            for k in range(num_runs):
                with open(str(k)+".json",) as f:
                    single_result=json.load(f)
                if k==0:
                    overall_result=single_result
                else:
                    for key, value in single_result.items():
                        overall_result[str(key)]=overall_result[str(key)]+value
            filename=str((i+1)*5)
            if j==0:
                filename=filename+'r'
            if j==1:
                filename=filename+'c'
            for k in range(len(overall_result)):
                overall_result[str(k)]=overall_result[str(k)]/num_runs
            with open(filename+".csv","w") as f:
                for k in range(len(overall_result)):
                    if (i==0 and k<len(overall_result)-11) or (i==1 and k<len(overall_result)-23):
                        ground_truth=0
                    else:
                        ground_truth=1
                    f.write(str(k+1)+","+str(overall_result[str(k)])+","+str(ground_truth)+"\n")
