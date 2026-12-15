import { useEffect, useState, type FormEvent } from "react";
import Head from "next/head";
import { useRouter } from "next/router";
import {
  ApiClientError,
  createProject,
  listProjects,
  type AssessmentModule,
  type Project,
} from "@/lib/api";
import { Nav } from "@/components/Nav";

const MODULES: { value: AssessmentModule; label: string }[] = [
  { value: "software_lifecycle", label: "Software lifecycle" },
  { value: "cybersecurity", label: "Cybersecurity" },
  { value: "ai", label: "AI assessment" },
  { value: "cear", label: "CEAR" },
  { value: "tdar", label: "TDAR" },
  { value: "psur", label: "PSUR" },
];

export default function ProjectsPage() {
  const router = useRouter();
  const [projects, setProjects] = useState<Project[]>([]);
  const [name, setName] = useState("");
  const [manufacturer, setManufacturer] = useState("");
  const [deviceName, setDeviceName] = useState("");
  const [modules, setModules] = useState<AssessmentModule[]>(["software_lifecycle"]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listProjects()
      .then(setProjects)
      .catch((err) =>
        setError(err instanceof ApiClientError ? err.error.message : "Could not load projects"),
      )
      .finally(() => setLoading(false));
  }, []);

  function selectProject(project: Project) {
    localStorage.setItem("regintel_project_id", project.id);
    localStorage.setItem("regintel_project_name", project.name);
    router.push("/documents");
  }

  async function handleCreate(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const project = await createProject({
        name: name.trim(),
        manufacturer: manufacturer.trim(),
        device_name: deviceName.trim(),
        selected_assessment_modules: modules,
      });
      setProjects((current) => [project, ...current]);
      selectProject(project);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.error.message : "Could not create project");
    } finally {
      setSaving(false);
    }
  }

  return (
    <>
      <Head><title>Projects · RegIntel AI</title></Head>
      <div className="min-h-screen bg-gray-50">
        <Nav />
        <main className="max-w-4xl mx-auto px-4 py-8 grid gap-8 md:grid-cols-2">
          <section className="space-y-4">
            <div>
              <h1 className="text-lg font-semibold text-gray-900">Assessment projects</h1>
              <p className="text-sm text-gray-500 mt-1">
                Each submission has an isolated document and assessment workspace.
              </p>
            </div>
            {loading ? (
              <div className="h-20 rounded-xl bg-white animate-pulse" />
            ) : projects.length === 0 ? (
              <div className="rounded-xl border border-dashed border-gray-200 bg-white p-6 text-sm text-gray-400">
                No projects yet.
              </div>
            ) : (
              <div className="space-y-2">
                {projects.map((project) => (
                  <button
                    key={project.id}
                    onClick={() => selectProject(project)}
                    className="w-full rounded-xl border border-gray-200 bg-white p-4 text-left hover:border-brand-600 transition-colors"
                  >
                    <div className="flex justify-between gap-3">
                      <span className="text-sm font-medium text-gray-900">{project.name}</span>
                      <span className="text-xs text-gray-400">{project.document_count} documents</span>
                    </div>
                    <p className="text-xs text-gray-500 mt-1">
                      {project.manufacturer} · {project.device_name}
                    </p>
                  </button>
                ))}
              </div>
            )}
          </section>

          <form onSubmit={handleCreate} className="rounded-xl border border-gray-200 bg-white p-5 space-y-4 self-start">
            <h2 className="text-sm font-semibold text-gray-900">New assessment project</h2>
            {[
              ["Project name", name, setName],
              ["Manufacturer", manufacturer, setManufacturer],
              ["Device / product", deviceName, setDeviceName],
            ].map(([label, value, setter]) => (
              <label key={label as string} className="block text-xs font-medium text-gray-600">
                {label as string}
                <input
                  value={value as string}
                  onChange={(event) => (setter as (value: string) => void)(event.target.value)}
                  required
                  className="mt-1 w-full rounded-lg border border-gray-300 px-3 py-2 text-sm font-normal focus:border-brand-600 focus:outline-none"
                />
              </label>
            ))}
            <fieldset>
              <legend className="text-xs font-medium text-gray-600 mb-2">Assessment modules</legend>
              <div className="grid grid-cols-2 gap-2">
                {MODULES.map((module) => (
                  <label key={module.value} className="flex items-center gap-2 text-xs text-gray-600">
                    <input
                      type="checkbox"
                      checked={modules.includes(module.value)}
                      onChange={(event) =>
                        setModules((current) =>
                          event.target.checked
                            ? [...current, module.value]
                            : current.filter((value) => value !== module.value),
                        )
                      }
                    />
                    {module.label}
                  </label>
                ))}
              </div>
            </fieldset>
            {error && <p className="text-xs text-red-700">{error}</p>}
            <button
              type="submit"
              disabled={saving}
              className="w-full rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
            >
              {saving ? "Creating…" : "Create and open project"}
            </button>
          </form>
        </main>
      </div>
    </>
  );
}
