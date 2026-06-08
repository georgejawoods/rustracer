use std::f64;
use std::fs::File;
use std::io::{self, Write};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Copy, Clone, Debug, Default)]
struct Vec3 {
	x: f64,
	y: f64,
	z: f64,
}

impl Vec3 {
	fn new(x: f64, y: f64, z: f64) -> Self {
		Self { x, y, z }
	}
	fn length(&self) -> f64 {
		(self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
	}
	fn squared_length(&self) -> f64 {
		self.x * self.x + self.y * self.y + self.z * self.z
	}
	fn dot(u: &Self, v: &Self) -> f64 {
		u.x * v.x + u.y * v.y + u.z * v.z
	}
	fn cross(u: &Self, v: &Self) -> Self {
		Self::new(
			u.y * v.z - u.z * v.y,
			u.z * v.x - u.x * v.z,
			u.x * v.y - u.y * v.x,
		)
	}
	fn unit_vector(v: &Self) -> Self {
		*v / v.length()
	}
}

use std::ops::{Add, Div, Mul, Neg, Sub};

impl Add for Vec3 {
	type Output = Self;
	fn add(self, other: Self) -> Self {
		Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
	}
}

impl Sub for Vec3 {
	type Output = Self;
	fn sub(self, other: Self) -> Self {
		Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
	}
}

impl Mul<f64> for Vec3 {
	type Output = Self;
	fn mul(self, t: f64) -> Self {
		Self::new(self.x * t, self.y * t, self.z * t)
	}
}

impl Mul<Vec3> for Vec3 {
	type Output = Self;
	fn mul(self, other: Vec3) -> Self {
		Self::new(self.x * other.x, self.y * other.y, self.z * other.z)
	}
}

impl Div<f64> for Vec3 {
	type Output = Self;
	fn div(self, t: f64) -> Self {
		self * (1.0 / t)
	}
}

impl Neg for Vec3 {
	type Output = Self;
	fn neg(self) -> Self {
		Self::new(-self.x, -self.y, -self.z)
	}
}

#[derive(Clone, Copy, Debug)]
struct Ray {
	origin: Vec3,
	direction: Vec3,
}

impl Ray {
	fn new(origin: Vec3, direction: Vec3) -> Self {
		Self { origin, direction }
	}
	fn at(&self, t: f64) -> Vec3 {
		self.origin + self.direction * t
	}
}

// Simple RNG (LCG) to avoid external dependencies
struct SimpleRng {
	state: u64,
}

impl SimpleRng {
	fn new() -> Self {
		let seed = SystemTime::now()
			.duration_since(UNIX_EPOCH)
			.map(|d| d.as_secs())
			.unwrap_or(0) as u64;
		Self { state: seed ^ 0x9E3779B97F4A7C15 }
	}
	fn next_u64(&mut self) -> u64 {
		// Constants from Numerical Recipes
		self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
		self.state
	}
	fn next_f64(&mut self) -> f64 {
		let v = self.next_u64() >> 11; // 53 bits
		(v as f64) / ((1u64 << 53) as f64)
	}
	fn rand_range(&mut self, a: f64, b: f64) -> f64 {
		a + (b - a) * self.next_f64()
	}
}

fn random_in_unit_sphere(rng: &mut SimpleRng) -> Vec3 {
	loop {
		let p = Vec3::new(
			rng.rand_range(-1.0, 1.0),
			rng.rand_range(-1.0, 1.0),
			rng.rand_range(-1.0, 1.0),
		);
		if p.squared_length() < 1.0 {
			return p;
		}
	}
}

fn random_unit_vector(rng: &mut SimpleRng) -> Vec3 {
	Vec3::unit_vector(&random_in_unit_sphere(rng))
}

fn reflect(v: &Vec3, n: &Vec3) -> Vec3 {
	*v - *n * 2.0 * Vec3::dot(v, n)
}

fn refract(uv: &Vec3, n: &Vec3, etai_over_etat: f64) -> Option<Vec3> {
	let cos_theta = f64::min(Vec3::dot(&(-*uv), n), 1.0);
	let r_out_perp = (*uv + *n * cos_theta) * etai_over_etat;
	let r_out_perp_sq = r_out_perp.squared_length();
	let k = 1.0 - r_out_perp_sq;
	if k < 0.0 {
		None
	} else {
		let r_out_parallel = *n * -k.sqrt();
		Some(r_out_perp + r_out_parallel)
	}
}

#[derive(Clone, Copy)]
enum Material {
	Lambertian { albedo: Vec3 },
	Metal { albedo: Vec3, fuzz: f64 },
	Dielectric { ref_idx: f64 },
}

#[derive(Clone)]
struct HitRecord {
	p: Vec3,
	normal: Vec3,
	t: f64,
	front_face: bool,
	material: Material,
}

impl HitRecord {
	fn set_face_normal(&mut self, ray: &Ray, outward_normal: Vec3) {
		self.front_face = Vec3::dot(&ray.direction, &outward_normal) < 0.0;
		self.normal = if self.front_face { outward_normal } else { -outward_normal };
	}
}

trait Hittable {
	fn hit(&self, r: &Ray, t_min: f64, t_max: f64) -> Option<HitRecord>;
}

struct Sphere {
	center: Vec3,
	radius: f64,
	material: Material,
}

impl Sphere {
	fn new(center: Vec3, radius: f64, material: Material) -> Self {
		Self { center, radius, material }
	}
}

impl Hittable for Sphere {
	fn hit(&self, r: &Ray, t_min: f64, t_max: f64) -> Option<HitRecord> {
		let oc = r.origin - self.center;
		let a = r.direction.squared_length();
		let half_b = Vec3::dot(&oc, &r.direction);
		let c = oc.squared_length() - self.radius * self.radius;
		let discriminant = half_b * half_b - a * c;
		if discriminant < 0.0 {
			return None;
		}
		let sqrtd = discriminant.sqrt();
		let mut root = (-half_b - sqrtd) / a;
		if root < t_min || t_max < root {
			root = (-half_b + sqrtd) / a;
			if root < t_min || t_max < root {
				return None;
			}
		}
		let mut rec = HitRecord {
			t: root,
			p: r.at(root),
			normal: Vec3::new(0.0, 0.0, 0.0),
			front_face: false,
			material: self.material,
		};
		let outward_normal = (rec.p - self.center) / self.radius;
		rec.set_face_normal(r, outward_normal);
		Some(rec)
	}
}

struct HittableList {
	objects: Vec<Box<dyn Hittable>>,
}

impl HittableList {
	fn new() -> Self {
		Self { objects: Vec::new() }
	}
	fn add(&mut self, object: Box<dyn Hittable>) {
		self.objects.push(object);
	}
}

impl Hittable for HittableList {
	fn hit(&self, r: &Ray, t_min: f64, t_max: f64) -> Option<HitRecord> {
		let mut closest_so_far = t_max;
		let mut hit_rec: Option<HitRecord> = None;
		for obj in &self.objects {
			if let Some(temp_rec) = obj.hit(r, t_min, closest_so_far) {
				closest_so_far = temp_rec.t;
				hit_rec = Some(temp_rec);
			}
		}
		hit_rec
	}
}

fn schlick(cosine: f64, ref_idx: f64) -> f64 {
	let mut r0 = (1.0 - ref_idx) / (1.0 + ref_idx);
	r0 = r0 * r0;
	r0 + (1.0 - r0) * (1.0 - cosine).powi(5)
}

fn scatter(material: &Material, r_in: &Ray, rec: &HitRecord, rng: &mut SimpleRng) -> Option<(Vec3, Ray)> {
	match *material {
		Material::Lambertian { albedo } => {
			let mut scatter_direction = rec.normal + random_unit_vector(rng);
			if scatter_direction.squared_length() < 1e-8 {
				scatter_direction = rec.normal;
			}
			let scattered = Ray::new(rec.p, scatter_direction);
			Some((albedo, scattered))
		}
		Material::Metal { albedo, fuzz } => {
			let reflected = reflect(&Vec3::unit_vector(&r_in.direction), &rec.normal);
			let scattered = Ray::new(rec.p, reflected + random_in_unit_sphere(rng) * fuzz);
			if Vec3::dot(&scattered.direction, &rec.normal) > 0.0 {
				Some((albedo, scattered))
			} else {
				None
			}
		}
		Material::Dielectric { ref_idx } => {
			let attenuation = Vec3::new(1.0, 1.0, 1.0);
			let etai_over_etat = if rec.front_face { 1.0 / ref_idx } else { ref_idx };
			let unit_direction = Vec3::unit_vector(&r_in.direction);
			let cos_theta = f64::min(Vec3::dot(&(-unit_direction), &rec.normal), 1.0);
			let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
			let cannot_refract = etai_over_etat * sin_theta > 1.0;
			let direction = if cannot_refract || schlick(cos_theta, etai_over_etat) > rng.next_f64() {
				reflect(&unit_direction, &rec.normal)
			} else {
				refract(&unit_direction, &rec.normal, etai_over_etat).unwrap()
			};
			Some((attenuation, Ray::new(rec.p, direction)))
		}
	}
}

struct Camera {
	origin: Vec3,
	lower_left_corner: Vec3,
	horizontal: Vec3,
	vertical: Vec3,
	u: Vec3,
	v: Vec3,
	w: Vec3,
	lens_radius: f64,
}

impl Camera {
	fn new(lookfrom: Vec3, lookat: Vec3, vup: Vec3, vfov: f64, aspect: f64, aperture: f64, focus_dist: f64) -> Self {
		let theta = vfov.to_radians();
		let h = (theta / 2.0).tan();
		let viewport_height = 2.0 * h;
		let viewport_width = aspect * viewport_height;

		let w = Vec3::unit_vector(&(lookfrom - lookat));
		let u = Vec3::unit_vector(&Vec3::cross(&vup, &w));
		let v = Vec3::cross(&w, &u);

		let origin = lookfrom;
		let horizontal = u * viewport_width * focus_dist;
		let vertical = v * viewport_height * focus_dist;
		let lower_left_corner = origin - horizontal / 2.0 - vertical / 2.0 - w * focus_dist;

		Self {
			origin,
			lower_left_corner,
			horizontal,
			vertical,
			u,
			v,
			w,
			lens_radius: aperture / 2.0,
		}
	}

	fn get_ray(&self, s: f64, t: f64, rng: &mut SimpleRng) -> Ray {
		let rd = random_in_unit_disk(rng) * self.lens_radius;
		let offset = self.u * rd.x + self.v * rd.y;
		Ray::new(
			self.origin + offset,
			self.lower_left_corner + self.horizontal * s + self.vertical * t - self.origin - offset,
		)
	}
}

fn random_in_unit_disk(rng: &mut SimpleRng) -> Vec3 {
	loop {
		let p = Vec3::new(rng.rand_range(-1.0, 1.0), rng.rand_range(-1.0, 1.0), 0.0);
		if p.squared_length() < 1.0 {
			return p;
		}
	}
}

fn ray_color(r: &Ray, world: &dyn Hittable, depth: i32, rng: &mut SimpleRng) -> Vec3 {
	if depth <= 0 {
		return Vec3::new(0.0, 0.0, 0.0);
	}
	if let Some(rec) = world.hit(r, 0.001, f64::INFINITY) {
		if let Some((attenuation, scattered)) = scatter(&rec.material, r, &rec, rng) {
			return attenuation * ray_color(&scattered, world, depth - 1, rng);
		}
		return Vec3::new(0.0, 0.0, 0.0);
	}
	let unit_direction = Vec3::unit_vector(&r.direction);
	let t = 0.5 * (unit_direction.y + 1.0);
	Vec3::new(1.0, 1.0, 1.0) * (1.0 - t) + Vec3::new(0.5, 0.7, 1.0) * t
}

fn clamp(x: f64, min: f64, max: f64) -> f64 {
	if x < min {
		min
	} else if x > max {
		max
	} else {
		x
	}
}

fn write_color(mut out: &mut impl Write, pixel_color: Vec3, samples_per_pixel: u32) -> io::Result<()> {
	let mut r = pixel_color.x;
	let mut g = pixel_color.y;
	let mut b = pixel_color.z;

	let scale = 1.0 / samples_per_pixel as f64;
	r = (scale * r).sqrt();
	g = (scale * g).sqrt();
	b = (scale * b).sqrt();

	let ir = (256.0 * clamp(r, 0.0, 0.999)) as i32;
	let ig = (256.0 * clamp(g, 0.0, 0.999)) as i32;
	let ib = (256.0 * clamp(b, 0.0, 0.999)) as i32;
	writeln!(out, "{} {} {}", ir, ig, ib)
}

fn main() -> io::Result<()> {
	// Image
	let aspect_ratio = 3.0 / 2.0;
	let image_width = 1200;
	let image_height = (image_width as f64 / aspect_ratio) as usize;
	let samples_per_pixel = 50;
	let max_depth = 50;

	// World
	let mut world = HittableList::new();

	let material_ground = Material::Lambertian { albedo: Vec3::new(0.8, 0.8, 0.0) };
	let material_center = Material::Lambertian { albedo: Vec3::new(0.1, 0.2, 0.5) };
	let material_left = Material::Dielectric { ref_idx: 1.5 };
	let material_right = Material::Metal { albedo: Vec3::new(0.8, 0.6, 0.2), fuzz: 0.0 };

	world.add(Box::new(Sphere::new(Vec3::new(0.0, -100.5, -1.0), 100.0, material_ground)));
	world.add(Box::new(Sphere::new(Vec3::new(0.0, 0.0, -1.0), 0.5, material_center)));
	world.add(Box::new(Sphere::new(Vec3::new(-1.0, 0.0, -1.0), 0.5, material_left)));
	world.add(Box::new(Sphere::new(Vec3::new(-1.0, 0.0, -1.0), -0.45, material_left)));
	world.add(Box::new(Sphere::new(Vec3::new(1.0, 0.0, -1.0), 0.5, material_right)));

	// Camera
	let lookfrom = Vec3::new(3.0, 3.0, 2.0);
	let lookat = Vec3::new(0.0, 0.0, -1.0);
	let vup = Vec3::new(0.0, 1.0, 0.0);
	let dist_to_focus = (lookfrom - lookat).length();
	let aperture = 2.0;
	let cam = Camera::new(lookfrom, lookat, vup, 20.0, aspect_ratio, aperture, dist_to_focus);

	let mut rng = SimpleRng::new();

	let mut file = File::create("image.ppm")?;
	writeln!(file, "P3")?;
	writeln!(file, "{} {}", image_width, image_height)?;
	writeln!(file, "255")?;

	for j in (0..image_height).rev() {
		eprintln!("Scanlines remaining: {}", j);
		for i in 0..image_width {
			let mut pixel_color = Vec3::new(0.0, 0.0, 0.0);
			for _s in 0..samples_per_pixel {
				let u = (i as f64 + rng.next_f64()) / (image_width as f64 - 1.0);
				let v = (j as f64 + rng.next_f64()) / (image_height as f64 - 1.0);
				let r = cam.get_ray(u, v, &mut rng);
				pixel_color = pixel_color + ray_color(&r, &world, max_depth, &mut rng);
			}
			write_color(&mut file, pixel_color, samples_per_pixel)?;
		}
	}
	eprintln!("Done. Wrote image.ppm");
	Ok(())
}

