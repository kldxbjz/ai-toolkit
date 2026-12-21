import torch
from diffusers import DDPMScheduler, EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline
from PIL import Image, ImageOps

from toolkit.models.base_model import BaseModel
from toolkit.prompt_utils import PromptEmbeds


class InstructPix2Pix(BaseModel):
    arch = "instruct_pix2pix"

    def load_model(self):
        self.pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            self.model_config.name_or_path,
            variant=self.model_config.model_kwargs.get("variant"),
            torch_dtype=self.torch_dtype,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        self.model = self.pipeline.unet.to(self.device_torch).requires_grad_(False).eval()
        self.vae = self.pipeline.vae.to(self.vae_device_torch, self.vae_torch_dtype).requires_grad_(False).eval()
        self.text_encoder = self.pipeline.text_encoder.to(self.te_device_torch, self.te_torch_dtype).requires_grad_(False).eval()
        self.tokenizer = self.pipeline.tokenizer
        if (self.model.config.in_channels, self.model.config.out_channels) != (8, 4):
            raise ValueError("InstructPix2Pix requires an 8-input, 4-output U-Net")
        self.noise_scheduler = DDPMScheduler.from_config(self.pipeline.scheduler.config)
        if self.noise_scheduler.config.prediction_type != "epsilon":
            raise ValueError("This integration expects an epsilon-prediction checkpoint")
        self.pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipeline.scheduler.config)
        self.vae_scale_factor = self.pipeline.vae_scale_factor
        self.is_loaded = True

    def get_prompt_embeds(self, prompt):
        # SampleConfig uses False for an omitted negative prompt.
        prompts = prompt if isinstance(prompt, list) else [prompt]
        prompts = ["" if p is False or p is None else p for p in prompts]
        # Ask the editing pipeline for a single branch of CLIP embeddings.
        embeds = self.pipeline._encode_prompt(prompts, self.text_encoder.device, 1, False)
        return PromptEmbeds(embeds)

    def get_noise_prediction(self, latent_model_input, timestep, text_embeddings, batch, **kwargs):
        if batch is None or batch.control_tensor is None or any(
            item.control_tensor is None for item in batch.file_items
        ):
            raise ValueError("Every edited target needs a matching source image in datasets[].control_path")
        with torch.no_grad():
            self.vae.to(self.vae_device_torch)
            source = batch.control_tensor.to(self.vae_device_torch, self.vae_torch_dtype)
            # The reference uses the unscaled posterior mode for the original image.
            source_latents = self.vae.encode(source * 2 - 1).latent_dist.mode().to(latent_model_input)
        if source_latents.shape != latent_model_input.shape:
            raise ValueError("Use aligned source/target crops and one conditional prediction per training item")
        model_input = torch.cat([latent_model_input, source_latents], dim=1)
        return self.unet(model_input, timestep, encoder_hidden_states=text_embeddings.text_embeds).sample

    def get_generation_pipeline(self):
        return self.pipeline

    def generate_single_image(self, pipeline, gen_config, conditional_embeds, unconditional_embeds, generator, extra):
        if not gen_config.ctrl_img:
            raise ValueError("A preview requires samples[].ctrl_img (the image to edit)")
        with Image.open(gen_config.ctrl_img) as original:
            source = ImageOps.fit(original.convert("RGB"), (gen_config.width, gen_config.height))
        return pipeline(
            image=source,
            prompt_embeds=conditional_embeds.text_embeds,
            negative_prompt_embeds=unconditional_embeds.text_embeds,
            guidance_scale=gen_config.guidance_scale,
            num_inference_steps=gen_config.num_inference_steps,
            generator=generator,
            **extra,
        ).images[0]

    def get_model_has_grad(self):
        return any(p.requires_grad for p in self.model.parameters())

    def get_te_has_grad(self):
        return any(p.requires_grad for p in self.text_encoder.parameters())
