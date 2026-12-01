from sklearn.metrics import classification_report
from src.logger import logger
def model_evaluate(y_test,y_pred):
    try:
        logger.info("starting model evaluation")
        report = classification_report(y_test,y_pred)
        
        logger.info("model evaluation completed successfully.")
        logger.info(f"classification report : \n{report}")
        return report
        
        
    except Exception as e:
        logger.exception(f'error in model evaluate:{e}')
        
    raise