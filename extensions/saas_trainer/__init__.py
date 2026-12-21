from toolkit.extension import Extension


class SaasTrainerExtension(Extension):
    uid = "saas_diffusion_trainer"
    name = "Diffusion trainer with local checkpoint archives"

    @classmethod
    def get_process(cls):
        from .trainer import SaasDiffusionTrainer
        return SaasDiffusionTrainer


AI_TOOLKIT_EXTENSIONS = [SaasTrainerExtension]
