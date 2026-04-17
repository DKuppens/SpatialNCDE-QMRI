import logging

from utils.metrics.MetricCreator import MetricCreator


def compute_metrics(subject, metric_dict, metrics_parameters, type, application, study):

    if type not in metric_dict.keys():
        metric_dict[type] = {}
    if application not in metric_dict[type].keys():
        metric_dict[type][application] = {}
    if study not in metric_dict[type][application].keys():
        metric_dict[type][application][study] = {}

    for metric_module, metric_parameters in metrics_parameters.items():
        if metric_parameters['qmri_model'] == 'IVIM':
            parameter_names = ['D', 'Dp', 'f', 'S0', 'signals']
            supervised_parameter_names = ['D_image', 'Dp_image', 'f_image', 'S0_image', 'signals']
            pred_parameter_names = ['prediction_D', 'prediction_Dp', 'prediction_f', 'prediction_S0', 'prediction_signal_pred']

        for parameter_name, supervised_parameter_name, pred_parameter_name in \
                zip(parameter_names, supervised_parameter_names, pred_parameter_names):
            if parameter_name not in metric_dict[type][application][study].keys():
                metric_dict[type][application][study][parameter_name] = {}

            metric = MetricCreator.create(metric_module)
            metric_name = metric_module.rsplit('.', 1)[1]
            if metric_name not in metric_dict[type][application][study][parameter_name].keys():
                metric_dict[type][application][study][parameter_name][metric_name] = []

            try:
                metric_value = metric(subject.get(pred_parameter_name).numpy(),
                                      subject.get(supervised_parameter_name).numpy(),
                                      metric_parameters['range'][parameter_name])
                metric_dict[type][application][study][parameter_name][metric_name].append(metric_value)
            except AttributeError:
                logging.info(f'error: {metric_name} not possible')
                pass
    return metric_dict

