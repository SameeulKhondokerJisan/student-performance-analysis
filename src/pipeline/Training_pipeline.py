"""Run the whole training pipeline: python -m src.pipeline.Training_pipeline (from the repository root)."""
from src.components.Data_ingestion import DataIngestion
from src.components.Data_transformation import DataTransformation
from src.components.Model_trainer import ModelTrainer


def main():
    train_data, test_data = DataIngestion().initiate_data_ingestion()
    train_arr, test_arr, _ = DataTransformation().initiate_data_transformation(train_data, test_data)
    print(ModelTrainer().initiate_model_trainer(train_arr, test_arr))


if __name__ == "__main__":
    main()
