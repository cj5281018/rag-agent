interface HeaderProps {
  title: string;
  children?: React.ReactNode;
}

export default function Header({ title, children }: HeaderProps) {
  return (
    <header className="h-14 border-b border-gray-200 flex items-center justify-between px-6 bg-white">
      <h2 className="text-lg font-semibold text-gray-800">{title}</h2>
      <div className="flex items-center gap-3">{children}</div>
    </header>
  );
}
