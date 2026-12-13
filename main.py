from train_model import main as train
from evaluate_model import main as evaluate
from predict_customer import main as predict


def main():
    while True:
        print("\n" + "=" * 50)
        print("CREDIT DEFAULT RISK ASSESSOR")
        print("=" * 50)
        print("1. Train model")
        print("2. Evaluate model")
        print("3. Assess a sample customer")
        print("4. Run complete analysis")
        print("5. Exit")
        choice = input("\nSelect an option: ").strip()
        if choice == "1":
            train()
        elif choice == "2":
            evaluate()
        elif choice == "3":
            predict()
        elif choice == "4":
            train()
            evaluate()
        elif choice == "5":
            print("Exiting program.")
            break
        else:
            print("Invalid option. Please try again.")

if __name__ == "__main__":
    main()