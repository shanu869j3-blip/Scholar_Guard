from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Download public scholarship PDFs and train the PDF text fraud classifier."

    def add_arguments(self, parser):
        parser.add_argument("--max-files", type=int, default=80)
        parser.add_argument("--fake-count", type=int, default=24)

    def handle(self, *args, **options):
        from apps.fraud_detection.public_pdf_dataset import build_and_train_public_pdf_model

        result = build_and_train_public_pdf_model(
            max_files=options["max_files"],
            fake_count=options["fake_count"],
        )

        metrics = result["metrics"]
        self.stdout.write(self.style.SUCCESS("Public PDF model training complete."))
        self.stdout.write(f"Downloaded public PDFs: {result['real_downloads']}")
        self.stdout.write(f"Training rows: {result['training_rows']}")
        self.stdout.write(f"Accuracy: {metrics['accuracy']:.4f}")
        self.stdout.write(f"Weighted F1: {metrics['weighted_f1']:.4f}")
        self.stdout.write(f"Model: {result['model_path']}")
        self.stdout.write(f"Sources: {result['sources_path']}")
