import logging
import numpy as np

from models.FunctionCreator import FunctionCreator
from qmri.visualization.VisualizationCreator import VisualizationCreator
from utils.metrics.compute_metrics import compute_metrics

import matplotlib
matplotlib.use('Agg')

def evaluation(model, parameters, data, device, target_folder):
    """
    evaluates a model on the data from test_loader and test_sim_loader
    Args:
        model: model to use for evaluation
        parameters: dict, parameters
        data: dict, containing  object containing in vivo test data
        device: device, either cuda or cpu
        target_folder: str, target folder path

    Returns:
        dict containing predictions on in vivo or simulation data
    """
    metric_dict = {}
    for type in data.keys():
        type_folder = target_folder + '/plots/' + type
        for application in data[type].keys():
            application_folder = type_folder + '/' + application
            for study in data[type][application].keys():
                study_folder = application_folder + '/' + study
                for subject_id, subject in enumerate(data[type][application][study]):
                    subject_folder = study_folder + '/' + str(subject_id)
                    logging.info(f'predicting results for subject {subject_id} of study {study}')
                    prediction_function = FunctionCreator.create(parameters['model']['prediction_function'])
                    subject = prediction_function(model, subject, parameters, device)
                    data[type][application][study][subject_id] = subject

                    metric_dict = compute_metrics(subject, metric_dict, parameters['metrics'], type, application, study)

                    for visualization_module, module_parameters in parameters['visualization'].items():
                        visualizer = VisualizationCreator.create(visualization_module)
                        function_name = visualization_module.rsplit('.', 1)[1]
                        try:
                            visualizer(subject, module_parameters, subject_folder, name=function_name)
                        except Exception as e:
                            logging.info(f'error: {str(e)}, {function_name} plots not possible')
                            pass

                parameter_keys = list(metric_dict[type][application][study].keys())
                for parameter in parameter_keys:
                    metric_keys = list(metric_dict[type][application][study][parameter].keys())
                    for metric in metric_keys:
                        metric_dict[type][application][study][parameter][metric] = \
                            metric_dict[type][application][study][parameter][metric]
                        metric_dict[type][application][study][parameter][metric + '_mean'] = \
                            np.average(np.array(metric_dict[type][application][study][parameter][metric]))

    return data, metric_dict
