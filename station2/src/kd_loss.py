"""Station 2: Verlust für Logit-Wissensdestillation nach Hinton et al. (2015)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml


# Verlust für Knowledge Distillation

class KnowledgeDistillationLoss(nn.Module):

    """L = (1 - α) · CE(z_s, y) + α · T² · KL(softmax(z_t/T) || softmax(z_s/T)).

    α = 0 entspricht reinem Fine-Tuning (E1). Der Faktor T² hält das Verhältnis
    beider Terme über verschiedene Temperaturen ungefähr konstant.
    Rückgabe: Gesamtverlust, CE-Anteil und T²-skalierter KD-Anteil.
    """
    def __init__(
        self,
        kd_alpha=0.5,
        temperature=4.0
    ):

        super().__init__()

        if not 0.0 <= kd_alpha <= 1.0:

            raise ValueError(
                "Alpha muss zwischen 0 und 1 liegen"
            )

        if temperature <= 0:

            raise ValueError(
                "Temperature muss größer als 0 sein"
            )

        self.kd_alpha = float(kd_alpha)
        self.temperature = float(temperature)

    def forward(
        self,
        student_logits,
        labels,
        teacher_logits=None
    ):

        # Cross-Entropy zu den harten Labels (T = 1)
        ce_loss = F.cross_entropy(
            student_logits,
            labels
        )

        # E1: reines Fine-Tuning ohne KD
        if self.kd_alpha == 0:

            zero_loss = ce_loss.new_zeros(())

            return ce_loss, ce_loss, zero_loss

        if teacher_logits is None:

            raise ValueError(
                "Teacher-Logits fehlen"
            )

        if student_logits.shape != teacher_logits.shape:

            raise ValueError(
                "Teacher und Student haben unterschiedliche Formen"
            )

        T = self.temperature

        # Log-Wahrscheinlichkeiten bei Temperatur T
        student_log_probs = F.log_softmax(
            student_logits / T,
            dim=1
        )

        # detach(): der eingefrorene Teacher erhält keinen Gradienten
        teacher_log_probs = F.log_softmax(
            teacher_logits.detach() / T,
            dim=1
        )

        teacher_probs = teacher_log_probs.exp()

        # KL(p_t || p_s) von Hand, weil DirectML xlogy (aus F.kl_div) nicht unterstützt
        # Summe über Klassen, Mittel über den Batch (batchmean); T² gleicht die näherungsweise mit 1/T² schrumpfenden Gradienten aus
        kd_loss = (
            teacher_probs *
            (teacher_log_probs - student_log_probs)
        ).sum(dim=1).mean() * (T ** 2)

        # Gesamtverlust: (1 - α) · CE + α · T² · KL
        total_loss = (
            (1 - self.kd_alpha) * ce_loss
            + self.kd_alpha * kd_loss
        )

        return total_loss, ce_loss, kd_loss
# Funktionstest auf CPU und DirectML

def test_loss(device):

    print("\n" + "=" * 60)
    print("Test auf Gerät:", device)
    print("=" * 60)

    generator = torch.Generator()
    generator.manual_seed(42)

    # Synthetische Logits für 4 Bilder und 10 Klassen
    student_values = torch.randn(
        4, 10,
        generator=generator
    )

    teacher_values = torch.randn(
        4, 10,
        generator=generator
    )

    labels = torch.tensor(
        [0, 3, 5, 9],
        dtype=torch.long
    ).to(device)

    experiments = [
        ("E1", 0.00, 4.0),
        ("E2", 0.25, 4.0),
        ("E3", 0.50, 4.0),
        ("E4", 0.75, 4.0),
        ("E5", 0.50, 2.0),
        ("E6", 0.50, 8.0)
    ]

    results = {}

    for name, alpha, temperature in experiments:

        student_logits = (
            student_values.to(device)
            .detach()
            .requires_grad_(True)
        )

        teacher_logits = (
            teacher_values.to(device)
            .detach()
            .requires_grad_(True)
        )

        criterion = KnowledgeDistillationLoss(
            kd_alpha=alpha,
            temperature=temperature
        )

        total_loss, ce_loss, kd_loss = criterion(
            student_logits,
            labels,
            teacher_logits if alpha > 0 else None
        )

        # Verlustwerte überprüfen
        for loss in (
            total_loss,
            ce_loss,
            kd_loss
        ):

            if not torch.isfinite(
                loss.detach().cpu()
            ):

                raise RuntimeError(
                    "Ungültiger Loss"
                )

        # Gewichtung überprüfen
        expected_loss = (
            (1 - alpha) * ce_loss
            + alpha * kd_loss
        )

        if not torch.allclose(
            total_loss.detach().cpu(),
            expected_loss.detach().cpu(),
            atol=1e-6
        ):

            raise RuntimeError(
                "Loss-Berechnung fehlerhaft"
            )

        # Backward-Test
        total_loss.backward()

        if student_logits.grad is None:

            raise RuntimeError(
                "Student-Gradient fehlt"
            )

        gradients = (
            student_logits.grad.detach().cpu()
        )

        if not torch.isfinite(gradients).all():

            raise RuntimeError(
                "Student-Gradient ungültig"
            )

        # Teacher darf keinen Gradienten erhalten
        if teacher_logits.grad is not None:

            raise RuntimeError(
                "Teacher hat unerlaubte Gradienten"
            )

        print(f"\nExperiment: {name}")
        print(f"Alpha: {alpha}")
        print(f"Temperature: {temperature}")
        print(f"CE-Loss: {ce_loss.item():.6f}")
        print(f"KD-Loss skaliert: {kd_loss.item():.6f}")
        print(f"Total Loss: {total_loss.item():.6f}")
        print("Backward: BESTANDEN")
        print("Teacher-Gradient: KEINER")

        results[name] = (
            total_loss.detach().cpu(),
            gradients.clone()
        )

    return results


# Vergleich CPU gegen DirectML

def compare_results(cpu_results, gpu_results):

    print("\n" + "=" * 60)
    print("CPU-GPU-VERGLEICH")
    print("=" * 60)

    tolerance = 0.001

    for name in cpu_results:

        cpu_loss, cpu_grad = cpu_results[name]

        gpu_loss, gpu_grad = gpu_results[name]

        loss_difference = (
            cpu_loss - gpu_loss
        ).abs().item()

        gradient_difference = (
            cpu_grad - gpu_grad
        ).abs().max().item()

        print(f"\n{name}")

        print(
            "Loss-Abweichung:",
            loss_difference
        )

        print(
            "Gradienten-Abweichung:",
            gradient_difference
        )

        if loss_difference > tolerance:

            raise RuntimeError(
                "Loss-Abweichung zu groß"
            )

        if gradient_difference > tolerance:

            raise RuntimeError(
                "Gradienten-Abweichung zu groß"
            )

        print("Vergleich bestanden")


# Hauptprogramm

def main():

    print("=" * 60)
    print("Station 2 - Knowledge Distillation Loss")
    print("=" * 60)

    cpu = torch.device("cpu")

    gpu = torch_directml.device()

    cpu_results = test_loss(cpu)

    gpu_results = test_loss(gpu)

    compare_results(
        cpu_results,
        gpu_results
    )

    print("\n" + "=" * 60)
    print("ABSCHLUSS")
    print("=" * 60)

    print("Alle 6 Experimente erfolgreich getestet")
    print("Cross-Entropy: BESTANDEN")
    print("Knowledge Distillation: BESTANDEN")
    print("CPU-Test: BESTANDEN")
    print("GPU-Test: BESTANDEN")
    print("Gradienten-Test: BESTANDEN")
    print("Teacher ohne Gradienten: BESTANDEN")
    print("Kein Modelltraining durchgeführt")


if __name__ == "__main__":
    main()