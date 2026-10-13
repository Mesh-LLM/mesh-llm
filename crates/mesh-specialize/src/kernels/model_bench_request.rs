pub struct ModelBenchRequest<'a> {
    pub tokens: &'a [u32],
    pub output_tokens: usize,
    pub repetitions: usize,
    pub capacity: Option<usize>,
}
