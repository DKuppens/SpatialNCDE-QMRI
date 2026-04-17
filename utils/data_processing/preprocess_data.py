
from utils.data_processing.ProcessorCreator import ProcessorCreator


def preprocess_data(data, preprocessing_dict):
    """

    Args:
        data: data dict
        preprocessing_dict: parameter dict containing all processing modules

    Returns: data dict

    """
    for preprocessing_module, preprocessing_parameters in preprocessing_dict.items():
        inclusion_criteria = preprocessing_parameters['inclusion_parameters']
        processor_parameters = preprocessing_parameters['processing_parameters']
        for type in data.keys():
            if type in inclusion_criteria['include_type']:
                for application in data[type].keys():
                    if application in inclusion_criteria['include_application']:
                        for study in data[type][application].keys():
                            if study in inclusion_criteria['include_study']:
                                for subject_idx, subject in enumerate(data[type][application][study]):
                                    processor = ProcessorCreator.create(preprocessing_module, processor_parameters)
                                    subject = processor(subject)
                                    data[type][application][study][subject_idx] = subject
    return data




