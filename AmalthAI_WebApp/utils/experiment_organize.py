import os
import yaml
import copy
import kubeflow.katib as katib
import random
from utils.load_config import load_config

'''
This file contains functions to conduct Katib experiments for different types of models: segmentation, object detection, and classification.
Each function creates a Katib experiment configuration, writes it to a YAML file, and then uses the Katib client to create and monitor the experiment.
'''

config = load_config("config.yml")
KATIB_NAMESPACE = config.get("kubeflow").get("namespace")
BASE_HOST_PATH = config.get("paths").get("base_host_path")

def conduct_experiment_seg(model_selection, timestamp_path, dataset, lr_left, lr_right, bs_left, bs_right, epochs_left, epochs_right, blur, scale, rotate, flip, user_slug):
    allowed_bs = [2, 4, 8, 16, 32, 64]
    filtered_bs = [str(x) for x in allowed_bs if bs_left <= x <= bs_right]

    basic_segmentation_katib_experiment = {
        "apiVersion": "kubeflow.org/v1beta1",
        "kind": "Experiment",
        "metadata": {
            "name": "random-experiment",
            "namespace": KATIB_NAMESPACE,
            "annotations": {
                "katib.kubeflow.org/metrics-collector-injection": "enabled"
            }
        },
        "spec": {
            "objective": {
                "type": "maximize",
                "goal": 0.4,
                "objectiveMetricName": "meaniou"
            },
            "algorithm": {
                "algorithmName": "random"
            },
            "parallelTrialCount": 1,
            "maxTrialCount": 1,
            "maxFailedTrialCount": 1,
            "parameters": [
                {
                    "name": "learning-rate",
                    "parameterType": "double",
                    "feasibleSpace": {"min": str(lr_left), "max": str(lr_right)}
                },
                {
                    "name": "batch-size",
                    "parameterType": "categorical",
                    "feasibleSpace": {"list": filtered_bs}
                },
                {
                    "name": "epochs",
                    "parameterType": "int",
                    "feasibleSpace": {"min": str(epochs_left), "max": str(epochs_right)}
                }
            ],
            "trialTemplate": {
                "retain": True,
                "primaryContainerName": "training-container",
                "trialParameters": [
                    {"name": "learningRate", "description": "Learning rate", "reference": "learning-rate"},
                    {"name": "batchSize", "description": "Batch size", "reference": "batch-size"},
                    {"name": "numEpochs", "description": "Epochs", "reference": "epochs"}
                ],
                "trialSpec": {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "spec": {
                        "template": {
                            "metadata": {
                                "annotations": {"sidecar.istio.io/inject": "false"}
                            },
                            "spec": {
                                "containers": [
                                    {
                                        "name": "training-container",
                                        "image": config["images"]["segmentation"],
                                        "imagePullPolicy": "IfNotPresent",
                                        "command": [
                                            "python",
                                            "-u",
                                            "/segmentation/train.py",
                                            "--config", "/segmentation/config.json",
                                            "--lr", "${trialParameters.learningRate}",
                                            "--bs", "${trialParameters.batchSize}",
                                            "--epochs", "${trialParameters.numEpochs}",
                                            "--localpath", timestamp_path,
                                            "--dataset", dataset,
                                            "--blur", str(blur).lower(),
                                            "--rotate", str(rotate).lower(),
                                            "--flip", str(flip).lower(),
                                            "--scale", str(scale).lower()
                                        ],
                                        "volumeMounts": [
                                            {"mountPath": "/dev/shm", "name": "shm"},
                                            {"mountPath": "/segmentation", "name": "segmentation"},
                                            {"mountPath": "/segm_datasets", "name": "segmentationdat"},
                                            {"mountPath": "/segmentationsave", "name": "segmentationsave"}
                                        ],
                                        "resources": {
                                            "limits": {
                                                "nvidia.com/gpu": "1"
                                            }
                                        }
                                    }
                                ],
                                "volumes": [
                                    {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}},
                                    {"name": "segmentation", "hostPath": {"path": "/host/Segmentation", "type": "Directory"}},
                                    {"name": "segmentationdat", "hostPath": {"path": f"/host/{user_slug}/Datasets/Segmentation", "type": "Directory"}},
                                    {"name": "segmentationsave", "hostPath": {"path": f"/host/{user_slug}/Segmentation", "type": "Directory"}}
                                ],
                                "restartPolicy": "OnFailure"
                            }
                        }
                    }
                }
            }
        }
    }

    config_file = f"/segmentation/configfiles/{model_selection.lower()}.json"

    unet_experiment = copy.deepcopy(basic_segmentation_katib_experiment)
    unet_experiment["metadata"]["name"] = f"{model_selection.lower()}-{random.randint(100, 9999)}"
    unet_experiment["spec"]["trialTemplate"]["trialSpec"]["spec"]["template"]["spec"]["containers"][0]["command"] = [
        "python",
        "-u",
        "/segmentation/train.py",
        "--config", config_file,
        "--lr", "${trialParameters.learningRate}",
        "--bs", "${trialParameters.batchSize}",
        "--epochs", "${trialParameters.numEpochs}",
        "--localpath", timestamp_path,
        "--dataset", dataset,
        "--blur", str(blur).lower(),
        "--rotate", str(rotate).lower(),
        "--flip", str(flip).lower(),
        "--scale", str(scale).lower()
    ]

    exp_dir = os.path.join(BASE_HOST_PATH, user_slug, "exps")
    os.makedirs(exp_dir, exist_ok=True)
    exp_path = os.path.join(exp_dir, f"seg_{model_selection.lower()}_{timestamp_path}.yaml")

    # Create YAML
    with open(exp_path, "w") as f:
        yaml.dump(unet_experiment, f, sort_keys=False)

    # Perform Katib Experiment based on yaml
    with open(exp_path, "r") as file:
        experiment_config = yaml.safe_load(file)

    katib_client = katib.KatibClient(namespace=KATIB_NAMESPACE)
    katib_client.create_experiment(experiment=experiment_config)
    result = katib_client.wait_for_experiment_condition(
        name=experiment_config['metadata']['name']
    )

    conditions = result.status.conditions
    for condition in conditions:
        print(condition.type)

    # Get the last condition
    last_condition = conditions[-1] if conditions else None

    # Return the last status type
    last_status_type = last_condition.type if last_condition else None
    print(type(last_status_type))

    # Return the last status type
    return last_status_type

def conduct_experiment_od(model_selection, timestamp_path, dataset, lr_left, lr_right, bs_left, bs_right, epochs_left, epochs_right, rotate, flip, scale, user_slug, transfer_learning):
    basic_yolo_katib_experiment = {
        "apiVersion": "kubeflow.org/v1beta1",
        "kind": "Experiment",
        "metadata": {
            "name": "random-experiment",
            "namespace": KATIB_NAMESPACE,
            "annotations": {
                "katib.kubeflow.org/metrics-collector-injection": "enabled"
            }
        },
        "spec": {
            "objective": {
                "type": "maximize",
                "goal": 0.4,
                "objectiveMetricName": "map5095"
            },
            "algorithm": {
                "algorithmName": "random"
            },
            "parallelTrialCount": 1,
            "maxTrialCount": 1,
            "maxFailedTrialCount": 1,
            "parameters": [
                {
                    "name": "learning-rate",
                    "parameterType": "double",
                    "feasibleSpace": {"min": str(lr_left), "max": str(lr_right)}
                },
                {
                    "name": "batch-size",
                    "parameterType": "int",
                    "feasibleSpace": {"min": str(bs_left), "max": str(bs_right)}
                },
                {
                    "name": "epochs",
                    "parameterType": "int",
                    "feasibleSpace": {"min": str(epochs_left), "max": str(epochs_right)}
                }
            ],
            "trialTemplate": {
                "retain": True,
                "primaryContainerName": "training-container",
                "trialParameters": [
                    {"name": "learningRate", "description": "Learning rate", "reference": "learning-rate"},
                    {"name": "batchSize", "description": "Batch size", "reference": "batch-size"},
                    {"name": "numEpochs", "description": "Epochs", "reference": "epochs"}
                ],
                "trialSpec": {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "spec": {
                        "template": {
                            "metadata": {
                                "annotations": {"sidecar.istio.io/inject": "false"}
                            },
                            "spec": {
                                "containers": [
                                    {
                                        "name": "training-container",
                                        "image": config["images"]["detection"],
                                        "imagePullPolicy": "IfNotPresent",
                                        "command": [
                                            "python",
                                            "-u",
                                            "/yolo/ultralytics/core_train.py",
                                            "--epochs", "${trialParameters.numEpochs}",
                                            "--bs", "${trialParameters.batchSize}",
                                            "--lr", "${trialParameters.learningRate}",
                                            "--dataset", dataset,
                                            "--timestamp", timestamp_path,
                                            "--rotate", str(rotate),
                                            "--flip", str(flip),
                                            "--scale", str(scale),
                                            "--transfer_learning", str(transfer_learning).lower()
                                        ],
                                        "volumeMounts": [
                                            {"mountPath": "/dev/shm", "name": "shm"},
                                            {"mountPath": "/yolo", "name": "yolo"},
                                            {"mountPath": "/yolosave", "name": "yolosave"},
                                            {"mountPath": "/objdet_datasets", "name": "objdetdat"}
                                        ],
                                        "resources": {
                                            "limits": {
                                                "nvidia.com/gpu": "1"
                                            }
                                        }
                                    }
                                ],
                                "volumes": [
                                    {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}},
                                    {"name": "yolo", "hostPath": {"path": "/host/ObjectDetection", "type": "Directory"}},
                                    {"name": "yolosave", "hostPath": {"path": f"/host/{user_slug}/ObjectDetection", "type": "Directory"}},
                                    {"name": "objdetdat", "hostPath": {"path": f"/host/{user_slug}/Datasets/Object-Detection", "type": "Directory"}}
                                ],
                                "restartPolicy": "OnFailure"
                            }
                        }
                    }
                }
            }
        }
    }
    config_file = f"/yolo/ultralytics/{model_selection.lower()}.py"
    
    yolo_experiment = copy.deepcopy(basic_yolo_katib_experiment)
    yolo_experiment["metadata"]["name"] = f"{model_selection.lower()}-{random.randint(100, 9999)}" 
    yolo_experiment["spec"]["trialTemplate"]["trialSpec"]["spec"]["template"]["spec"]["containers"][0]["command"] = [
        "python",
        "-u",
        config_file,
        "--epochs", "${trialParameters.numEpochs}",
        "--bs", "${trialParameters.batchSize}",
        "--lr", "${trialParameters.learningRate}",
        "--dataset", dataset,
        "--timestamp", timestamp_path,
        "--rotate", str(rotate).lower(),
        "--flip", str(flip).lower(),
        "--scale", str(scale).lower(),
        "--transfer_learning", str(transfer_learning).lower()
    ]

    exp_dir = os.path.join(BASE_HOST_PATH, user_slug, "exps")
    os.makedirs(exp_dir, exist_ok=True)
    exp_path = os.path.join(exp_dir, f"od_{model_selection.lower()}_{timestamp_path}.yaml")

    # Create YAML
    with open(exp_path, "w") as f:
        yaml.dump(yolo_experiment, f, sort_keys=False)

    # Perform Katib Experiment based on yaml
    with open(exp_path, "r") as file:
        experiment_config = yaml.safe_load(file)

    katib_client = katib.KatibClient(namespace=KATIB_NAMESPACE)
    katib_client.create_experiment(experiment=experiment_config)
    result = katib_client.wait_for_experiment_condition(
        name=experiment_config['metadata']['name']
    )

    conditions = result.status.conditions
    for condition in conditions:
        print(condition.type)

    # Get the last condition
    last_condition = conditions[-1] if conditions else None

    # Return the last status type
    last_status_type = last_condition.type if last_condition else None
    print(type(last_status_type))

    # Return the last status type
    return last_status_type

def conduct_experiment_cls(model_selection, timestamp_path, dataset, lr_left, lr_right, bs_left, bs_right, epochs_left, epochs_right, blur, rotate, flip, scale, dataset_already_split, user_slug, transfer_learning, multispectral=False, in_channels=None):
    backend_path = "/multispectral_classification" if multispectral else "/classification"
    dataset_path = "/multispectral_datasets" if multispectral else "/class_datasets"
    save_path = "/multispectral_classsave" if multispectral else "/classsave"
    backend_host = "/host/MultispectralClassification" if multispectral else "/host/Classification"
    dataset_host = (f"/host/{user_slug}/Datasets/Multispectral-Classification" if multispectral
                    else f"/host/{user_slug}/Datasets/Classification")
    save_host = (f"/host/{user_slug}/MultispectralClassification" if multispectral
                 else f"/host/{user_slug}/Classification")

    basic_classification_katib_experiment = {
        "apiVersion": "kubeflow.org/v1beta1",
        "kind": "Experiment",
        "metadata": {
            "name": "random-experiment",
            "namespace": KATIB_NAMESPACE,
            "annotations": {
                "katib.kubeflow.org/metrics-collector-injection": "enabled"
            }
        },
        "spec": {
            "objective": {
                "type": "maximize",
                "goal": 90,
                "objectiveMetricName": "accuracy"
            },
            "algorithm": {
                "algorithmName": "random"
            },
            "parallelTrialCount": 1,
            "maxTrialCount": 1,
            "maxFailedTrialCount": 1,
            "parameters": [
                {
                    "name": "learning-rate",
                    "parameterType": "double",
                    "feasibleSpace": {"min": str(lr_left), "max": str(lr_right)}
                },
                {
                    "name": "batch-size",
                    "parameterType": "int",
                    "feasibleSpace": {"min": str(bs_left), "max": str(bs_right)}
                },
                {
                    "name": "epochs",
                    "parameterType": "int",
                    "feasibleSpace": {"min": str(epochs_left), "max": str(epochs_right)}
                }
            ],
            "trialTemplate": {
                "retain": True,
                "primaryContainerName": "training-container",
                "trialParameters": [
                    {"name": "learningRate", "description": "Learning rate", "reference": "learning-rate"},
                    {"name": "batchSize", "description": "Batch size", "reference": "batch-size"},
                    {"name": "numEpochs", "description": "Epochs", "reference": "epochs"}
                ],
                "trialSpec": {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "spec": {
                        "template": {
                            "metadata": {
                                "annotations": {"sidecar.istio.io/inject": "false"}
                            },
                            "spec": {
                                "containers": [
                                    {
                                        "name": "training-container",
                                        "image": config["images"]["classification"],
                                        "imagePullPolicy": "IfNotPresent",
                                        "command": [
                                            "python",
                                            "-u",
                                            f"{backend_path}/train.py",
                                            "--dataset", dataset,
                                            "--model", model_selection,
                                            *(["--in_channels", str(in_channels)] if multispectral else []),
                                            "--epochs", "${trialParameters.numEpochs}",
                                            "--batch_size", "${trialParameters.batchSize}",
                                            "--lr", "${trialParameters.learningRate}",
                                            "--save_path", timestamp_path,
                                            "--blur", blur,
                                            "--rotate", rotate,
                                            "--flip", flip,
                                            "--scale", scale,
                                            "--dataset_already_split", str(dataset_already_split).lower(),
                                            "--transfer_learning", str(transfer_learning).lower()
                                        ],
                                        "volumeMounts": [
                                            {"mountPath": "/dev/shm", "name": "shm"},
                                            {"mountPath": backend_path, "name": "classification"},
                                            {"mountPath": dataset_path, "name": "classdat"},
                                            {"mountPath": save_path, "name": "classsave"}
                                        ],
                                        "resources": {
                                            "limits": {
                                                "nvidia.com/gpu": "1"
                                            }
                                        }
                                    }
                                ],
                                "volumes": [
                                    {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}},
                                    {"name": "classification", "hostPath": {"path": backend_host, "type": "Directory"}},
                                    {"name": "classdat", "hostPath": {"path": dataset_host, "type": "Directory"}},
                                    {"name": "classsave", "hostPath": {"path": save_host, "type": "Directory"}}
                                ],
                                "restartPolicy": "OnFailure"
                            }
                        }
                    }
                }
            }
        }
    }


    classification_experiment = copy.deepcopy(basic_classification_katib_experiment)
    classification_experiment["metadata"]["name"] = f"{model_selection.lower()}-{random.randint(100, 9999)}"
    classification_experiment["spec"]["trialTemplate"]["trialSpec"]["spec"]["template"]["spec"]["containers"][0]["command"] = [
        "python",
        "-u",
        f"{backend_path}/train.py",
        "--dataset", dataset,
        "--model", model_selection,
        *(["--in_channels", str(in_channels)] if multispectral else []),
        "--epochs", "${trialParameters.numEpochs}",
        "--batch_size", "${trialParameters.batchSize}",
        "--lr", "${trialParameters.learningRate}",
        "--save_path", timestamp_path,
        "--blur", str(blur).lower(),
        "--rotate", str(rotate).lower(),
        "--flip", str(flip).lower(),
        "--scale", str(scale).lower(),
        "--dataset_already_split", str(dataset_already_split).lower(),
        "--transfer_learning", str(transfer_learning).lower()
    ]

    exp_dir = os.path.join(BASE_HOST_PATH, user_slug, "exps")
    os.makedirs(exp_dir, exist_ok=True)
    prefix = "ms_cls" if multispectral else "cls"
    exp_path = os.path.join(exp_dir, f"{prefix}_{model_selection.lower()}_{timestamp_path}.yaml")

    # Create YAML
    with open(exp_path, "w") as f:
        yaml.dump(classification_experiment, f, sort_keys=False)

    # Perform Katib Experiment based on yaml
    with open(exp_path, "r") as file:
        experiment_config = yaml.safe_load(file)

    katib_client = katib.KatibClient(namespace=KATIB_NAMESPACE)
    katib_client.create_experiment(experiment=experiment_config)
    result = katib_client.wait_for_experiment_condition(
        name=experiment_config['metadata']['name']
    )

    conditions = result.status.conditions
    for condition in conditions:
        print(condition.type)

    # Get the last condition
    last_condition = conditions[-1] if conditions else None

    # Return the last status type
    last_status_type = last_condition.type if last_condition else None
    print(type(last_status_type))

    # Return the last status type
    return last_status_type