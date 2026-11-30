interface BrandProps {
  size?: 'small' | 'large'
  showName?: boolean
  nameClassName?: string
  className?: string
}

export default function Brand({
  size = 'small',
  showName = true,
  nameClassName = '',
  className = '',
}: BrandProps) {
  const large = size === 'large'

  return (
    <div className={`brand ${large ? 'brand-large' : ''} ${className}`} role="img" aria-label="Apex Recruit">
      <div className="brand-mark" aria-hidden="true">
        <img src="/favicon.svg" alt="" />
      </div>
      {showName && (
        <div className={`brand-copy ${nameClassName}`}>
          <strong>Apex Recruit</strong>
          <small>AI-powered hiring</small>
        </div>
      )}
    </div>
  )
}
