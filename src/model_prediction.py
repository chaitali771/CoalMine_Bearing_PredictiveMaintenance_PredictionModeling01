from src.logger import logger 

def model_predictor(automl, X_test_transform):
    try:
        logger.info("starting the model prediction on unseen data")
        y_pred = automl.predict(X_test_transform)
        
        logger.info("model prediction completed successfully.")
        return y_pred
    except Exception as e:
        logger.exception(f'error in model prediction:{e}')
        
    raise